import assert from 'node:assert/strict'
import { test } from 'node:test'
import { LOOK_AGAIN_MS, lookAgain, missingLabel, missingWhy } from './missing.ts'

test('a drive that is away is not called a missing file', () => {
  assert.equal(missingLabel('file'), 'File missing')
  assert.equal(missingLabel('outside'), 'File missing')
  assert.equal(missingLabel('drive'), 'Folder not reachable')
  assert.match(missingWhy('drive'), /connect it/)
})

test('every reason says the document still works', () => {
  for (const kind of ['file', 'drive', 'outside'] as const) {
    assert.match(missingWhy(kind), /It can still be read and searched here\.$/)
  }
})

test('coming back to the window looks at the disk again, but not on every click back', () => {
  assert.equal(lookAgain(null, 0), true)
  assert.equal(lookAgain(1000, 1000 + LOOK_AGAIN_MS - 1), false)
  assert.equal(lookAgain(1000, 1000 + LOOK_AGAIN_MS), true)
})
