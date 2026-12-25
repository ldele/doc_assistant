import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { LibraryDocument, TurnStep } from '../core/types'
import { foundRows, readStep, showsStep, stepLine } from './steps.ts'

const step = (s: Partial<TurnStep>): TurnStep => ({
  name: '', status: '', phase: null, scope_documents: null, passages: null, documents: [], little: false, ...s,
})
const doc = (id: string, title: string | null) => ({ id, title }) as LibraryDocument
const found = step({
  phase: 'found',
  passages: 4,
  documents: [
    { document_id: 'd2', filename: 'b.pdf', passages: 3 },
    { document_id: 'd1', filename: 'a.pdf', passages: 1 },
  ],
})

test('the line follows the turn, from the press to the last check', () => {
  assert.equal(stepLine(null, 28), 'Sending the question…')
  assert.equal(stepLine(step({ phase: 'reading' }), 28), 'Reading the question with the chat so far…')
  assert.equal(stepLine(step({ phase: 'searching' }), 28), 'Searching 28 documents…')
  assert.equal(stepLine(found, 28), 'Found 4 passages in 2 documents, writing the answer…')
  assert.equal(stepLine(step({ phase: 'checking' }), 28), 'Checking the claims…')
})

test('a chat on folders counts their documents, not the library', () => {
  assert.equal(stepLine(step({ phase: 'searching', scope_documents: 1 }), 28), 'Searching 1 document…')
  assert.equal(stepLine(step({ phase: 'searching', scope_documents: 1200 }), 9000), 'Searching 1,200 documents…')
})

test('an empty library, or an empty folder, claims no count and no answer', () => {
  assert.equal(stepLine(step({ phase: 'searching' }), 0), 'Searching…')
  assert.equal(stepLine(step({ phase: 'searching', scope_documents: 0 }), 28), 'Searching…')
  assert.equal(stepLine(step({ phase: 'found', passages: 0 }), 28), 'Found no passages')
})

test('one passage in one document is singular', () => {
  const one = step({ phase: 'found', passages: 1, documents: [{ document_id: 'd', filename: 'a', passages: 1 }] })
  assert.equal(stepLine(one, 28), 'Found 1 passage in 1 document, writing the answer…')
})

test('the line gives way to the answer, and comes back after its last word', () => {
  assert.equal(showsStep(null, ''), true)
  assert.equal(showsStep(found, ''), true)
  assert.equal(showsStep(found, 'The'), false)
  assert.equal(showsStep(step({ phase: 'checking' }), 'The answer.'), true)
})

test('found documents carry the title the Library shows, else the file name, in rank order', () => {
  assert.deepEqual(foundRows(found, [doc('d1', null), doc('d2', 'A title')]), [
    { key: 'd2', label: 'A title', passages: '3 passages' },
    { key: 'd1', label: 'a.pdf', passages: '1 passage' },
  ])
  assert.deepEqual(foundRows(step({ phase: 'checking' }), []), [])
  assert.deepEqual(foundRows(null, []), [])
})

test('a step this window cannot read is ignored, never thrown', () => {
  assert.equal(readStep('not json'), null)
  assert.equal(readStep('null'), null)
  assert.equal(readStep('{"name":"Searching documents","status":"Found 10 relevant passages"}'), null)
  assert.equal(readStep('{"phase":"a later version\'s step"}'), null)
  assert.equal(readStep('{"phase":"toString"}'), null)
  assert.deepEqual(readStep('{"phase":"searching"}'), step({ phase: 'searching' }))
})
