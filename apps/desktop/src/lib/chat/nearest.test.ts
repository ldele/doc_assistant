import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { LibraryDocument } from '../core/types'
import { NEAREST_SHOWN, nearestLine, nearestRows } from './nearest.ts'

const found = (id: string | null, filename: string) => ({ document_id: id, filename, passages: 1 })
const doc = (id: string, title: string | null) => ({ id, title }) as LibraryDocument

test('a chat on folders says nothing of the rest of the library', () => {
  assert.equal(nearestLine(false), 'Your library has little on this.')
  assert.equal(nearestLine(true), 'The documents searched have little on this.')
})

test('the papers carry their titles, and one that is gone is no door', () => {
  const rows = nearestRows(
    [found('d2', 'b.pdf'), found('gone', 'c.pdf'), found('d1', 'a.pdf')],
    [doc('d1', null), doc('d2', 'A title')],
  )
  assert.deepEqual(rows, [
    { key: 'd2', id: 'd2', label: 'A title' },
    { key: 'gone', id: null, label: 'c.pdf' },
    { key: 'd1', id: 'd1', label: 'a.pdf' },
  ])
})

test('only the first few are named', () => {
  const many = Array.from({ length: 9 }, (_, i) => found(`d${i}`, `${i}.pdf`))
  assert.equal(nearestRows(many, []).length, NEAREST_SHOWN)
})
