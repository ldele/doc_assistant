// The words around a repair (ADR-062, choice 3).
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { afterRepair, fileName, outcomeLine, repairQuestion, unindexedLine } from './repair.ts'
import type { RepairOutcome, RepairPreview, RepairState } from '../core/types/repair.ts'

const preview: RepairPreview = {
  action: 'rebuild-library',
  label: 'Rebuild the library from its documents',
  keeps: 'Your documents stay.',
  then: 'Then it asks.',
  moves: ['chroma', 'chroma_pc', 'skeleton', 'library.db-wal', 'library.db'].map((n) => `C:\\L\\${n}`),
  target: 'C:\\L\\repair\\2026-11-05-1013',
}
const state = (unindexed: number | null, gone = 0): RepairState =>
  ({ unindexed, unindexed_gone: gone }) as RepairState
const outcome = (over: Partial<RepairOutcome>): RepairOutcome => ({
  action: 'rebuild-index',
  moves: [{ source: 'a', target: 'b' }],
  refused: null,
  ...over,
})

test('the question names every part that moves, where to, and what is lost, before anything moves', () => {
  const [moves, keeps, then] = repairQuestion(preview)
  assert.equal(
    moves,
    'The search index, the concept map, and library.db move to C:\\L\\repair\\2026-11-05-1013. Nothing is deleted.',
  )
  assert.equal(keeps, preview.keeps)
  assert.equal(then, preview.then)
  assert.match(repairQuestion({ ...preview, moves: ['/l/settings.json'] })[0], /^Settings\.json moves to/)
})

test('a path is named by its last part, whichever way its slashes lean', () => {
  assert.equal(fileName('C:\\a b\\été\\'), 'été')
  assert.equal(fileName('/x/library.db'), 'library.db')
})

test('a repair that did nothing says why, never that it was done', () => {
  assert.equal(outcomeLine(outcome({ refused: 'It is in use.', moves: [] })), 'It is in use.')
  assert.match(outcomeLine(outcome({})), /set aside and is being rebuilt\.$/)
})

test('only a rebuilt library leads to its documents folder', () => {
  assert.equal(afterRepair(outcome({ action: 'rebuild-library' })), 'documents')
  assert.equal(afterRepair(outcome({ action: 'rebuild-library', refused: 'no' })), 'storage')
  assert.equal(afterRepair(outcome({})), 'storage')
  assert.equal(afterRepair(null), 'storage')
})

test('the documents search cannot find are counted, with the ones whose file is gone', () => {
  assert.equal(unindexedLine(state(null)), null)
  assert.equal(unindexedLine(state(0)), null)
  assert.equal(unindexedLine(state(1)), 'Search cannot find 1 document of this library yet.')
  assert.match(unindexedLine(state(1200, 2)) ?? '', /1,200 documents.*2 documents cannot be read again/)
  assert.match(unindexedLine(state(0, 1)) ?? '', /^1 document cannot be read again/)
})
