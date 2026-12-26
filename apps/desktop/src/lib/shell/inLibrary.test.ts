import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { InLibrary } from '../core/types/inLibrary'
import { checkLine, passageLine } from './inLibrary.ts'

const passage = { chunk_key: 'd1:0', page: 3, excerpt: 'We halve the rate.' }
const check = (c: Partial<InLibrary>): InLibrary => ({
  outcome: 'found', missing_words: [], documents: [], ...c,
})
const one = [{ document_id: 'd1', title: 'A', passages: [passage, passage] }]

test('each outcome has its own words, and only a found one says yes', () => {
  assert.deepEqual(checkLine(check({ documents: one })), {
    verdict: 'Yes.', detail: '2 passages in 1 document:',
  })
  assert.deepEqual(checkLine(check({ outcome: 'little', documents: one })), {
    verdict: 'Not sure.',
    detail: 'Your library may say it in other words. These come nearest:',
  })
  assert.deepEqual(checkLine(check({ outcome: 'empty' })), {
    verdict: 'Not yet.', detail: 'Your library holds no documents.',
  })
})

test('not found names the words that no document holds', () => {
  const not = (missing_words: string[]) => checkLine(check({ outcome: 'not_found', missing_words, documents: one }))
  assert.equal(not(['YOLO']).verdict, 'It does not seem so.')
  assert.equal(not(['YOLO']).detail, 'No document holds the word “YOLO” on its own. These come nearest:')
  assert.equal(
    not(['a', 'b', 'c']).detail,
    'No document holds the words “a”, “b” and “c” on their own. These come nearest:',
  )
})

test('nothing near is not announced', () => {
  assert.equal(checkLine(check({ outcome: 'not_found' })).detail, '')
})

test('a passage without a page starts at its words', () => {
  assert.equal(passageLine(passage), 'p. 3 · We halve the rate.')
  assert.equal(passageLine({ page: null, excerpt: 'Words.' }), 'Words.')
})
