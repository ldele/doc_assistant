import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { FieldCheck } from '../core/types/needsALook.ts'
import { checkText, foundLine, keywordsThatFit, metadataRows, noAbstractLine } from './documentpage.ts'

test('keywords: all when they fit, else whole ones with room for the button', () => {
  const words = ['assistant', 'judge', 'benchmark', 'battles', 'verdicts']
  assert.equal(keywordsThatFit(words, 2000), 5)
  const some = keywordsThatFit(words, 260)
  assert.ok(some >= 1 && some < 5)
  assert.ok(words.slice(0, some).join(' · ').length * 6.6 <= 260 - 84)
})

test('keywords: at least one, however narrow, and none for none', () => {
  assert.equal(keywordsThatFit(['a very long keyword indeed', 'b'], 40), 1)
  assert.equal(keywordsThatFit([], 400), 0)
})

test('no abstract: "beside" only when the page is beside', () => {
  assert.equal(noAbstractLine('none', true, 'pages'), 'No abstract could be read from the text. The first page is beside.')
  assert.match(noAbstractLine('none', false, 'pages'), /Source shows the first page\.$/)
  assert.equal(noAbstractLine('none', false, 'text-only'), 'No abstract could be read from the text.')
  assert.match(noAbstractLine('no_text', false, 'unavailable'), /not on disk/)
})

// ROADMAP 120: the page says which values the user wrote.
// ROADMAP 121: what indexing found, in one line above the abstract.
function current(over: object, warnings = 0): Parameters<typeof foundLine>[1] {
  return {
    kind: 'current',
    record: {
      states: { references: 'found', figures: 'found', tables: 'found' },
      references: { entries: 1052 },
      figures: { found: 1 },
      tables: { extracted: 3 },
      warnings: Array.from({ length: warnings }, () => ({})),
      ...over,
    },
  } as unknown as Parameters<typeof foundLine>[1]
}

test('the line: the check, what was found, and how many notes are at the foot of the page', () => {
  assert.equal(foundLine('healthy', current({})), 'Healthy · 1,052 references · 1 figure · 3 tables')
  assert.match(foundLine('marginal', current({}, 1)), /^Marginal .* · 1 note at the foot of the page$/)
  assert.match(foundLine('healthy', current({}, 2)), / · 2 notes at the foot of the page$/)
})

test('the line: none found is not "not looked for"', () => {
  const states = { references: 'none_found', figures: 'not_run', tables: 'found' }
  assert.equal(
    foundLine('healthy', current({ states })),
    'Healthy · no references · figures not looked for · 3 tables',
  )
})

test('the line: with no record it says so, and never counts', () => {
  assert.equal(foundLine(null, null), 'Text not checked')
  assert.equal(foundLine('healthy', { kind: 'loading' }), 'Healthy')
  assert.match(foundLine('healthy', { kind: 'never' }), /not recorded yet/)
  assert.match(foundLine('healthy', { kind: 'stale', when: 'x' }), /before the text changed/)
})

const paper = { title: 'On rings', authors: 'A. One, B. Two', year: 2020, doi: '10.1/x', edited_fields: [] }
const check = (field: FieldCheck['field'], label: string): FieldCheck => ({
  field,
  missing: label === 'missing',
  label,
  kind: `field_${field}`,
  finding: 'f',
})

test('metadata: the title is a line only when it is to check, and the DOI is never marked', () => {
  assert.deepEqual(
    metadataRows(paper, []).map((r) => [r.name, r.value]),
    [['Authors', 'A. One, B. Two'], ['Year', '2020'], ['DOI', '10.1/x']],
  )
  const [title] = metadataRows(paper, [check('title', 'page text, not a title?')])
  assert.deepEqual([title.name, title.check?.label], ['Title', 'page text, not a title?'])
  const doi = metadataRows({ ...paper, doi: null }, []).at(-1)
  assert.deepEqual([doi?.value, doi?.none, doi?.check], ['None found in the document', true, null])
})

test('metadata: what is missing is said, and what the user wrote is named', () => {
  const rows = metadataRows({ ...paper, authors: null, edited_fields: ['year'] }, [check('authors', 'missing')])
  assert.deepEqual([rows[0].value, rows[0].none, rows[0].check?.missing], ['Not known', true, true])
  assert.deepEqual(rows.map((r) => r.yours), [false, true, false])
})

test('metadata: a long author list is cut at a word, and the whole of it stays reachable', () => {
  const long = Array.from({ length: 40 }, (_, i) => `A. Author${i}`).join(', ')
  const [authors] = metadataRows({ ...paper, authors: long }, [])
  assert.match(authors.value, /Author\d+…$/)
  assert.ok(authors.value.length <= 161)
  assert.equal(authors.full, long)
})

test('a field to check names itself on a list', () => {
  assert.equal(checkText(check('authors', 'missing')), 'no authors')
  assert.equal(checkText(check('year', 'older than its references')), 'year: older than its references')
})
