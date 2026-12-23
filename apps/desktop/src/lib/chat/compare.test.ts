import { test } from 'node:test'
import assert from 'node:assert/strict'

import { compareGroups, foundFewer, moved, shownSource } from './compare.ts'
import type { CompareResult, CompareRow, CompareSource } from '../core/types'

const source = (identity: string, rank: number): CompareSource => ({
  rank, filename: `${identity}.pdf`, page: null, section: null, score: 0.5, excerpt: 'x', citation: `[${rank}] ${identity}.pdf`, identity,
})
const row = (identity: string, a: number | null, b: number | null): CompareRow => ({
  identity,
  source_a: a === null ? null : source(identity, a),
  source_b: b === null ? null : source(identity, b),
  status: a === null ? 'only_in_b' : b === null ? 'only_in_a' : 'in_both',
  rank_delta: a !== null && b !== null ? a - b : null,
})
const result = (asked: number, found: number): CompareResult => ({
  query: 'q', sources_a: [], rows: [], note: '', scope_label: null,
  sources_b: Array.from({ length: found }, (_, i) => source(`s${i}`, i + 1)),
  eff_a: { top_k: 10, use_multi_query: false },
  eff_b: { top_k: asked, use_multi_query: false },
})

test('what the settings change comes before what they do not', () => {
  const groups = compareGroups([row('a', 1, 1), row('b', null, 2), row('c', 2, null)])
  assert.deepEqual(groups.map((g) => [g.id, g.rows.length]), [['added', 1], ['left_out', 1], ['both', 1]])
  assert.deepEqual(compareGroups([row('a', 1, 1)]).map((g) => g.id), ['both'])
  assert.deepEqual(compareGroups([]), [])
})

test('a row shows your side, and where the passage moved', () => {
  assert.equal(shownSource(row('a', 3, 1))?.rank, 1)
  assert.equal(shownSource(row('a', 3, null))?.rank, 3)
  assert.equal(moved(row('a', 3, 1)), 'was 3, now 1')
  assert.equal(moved(row('a', 2, 2)), '')
  assert.equal(moved(row('a', null, 2)), '')
})

test('a short list says the search ran out, not that it was cut', () => {
  assert.match(foundFewer(result(20, 13)), /ask for 20 passages; the search found 13 different ones/)
  assert.match(foundFewer(result(20, 1)), /found 1 different one for/)
  assert.equal(foundFewer(result(15, 15)), '')
  assert.equal(foundFewer(result(15, 0)), '')
})
