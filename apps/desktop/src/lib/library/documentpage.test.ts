import { test } from 'node:test'
import assert from 'node:assert/strict'

import { byline, editedLine, foundLine, keywordsThatFit, noAbstractLine } from './documentpage.ts'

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

test('byline: whichever half is known', () => {
  assert.deepEqual(byline('A. Author', 2023), { text: 'A. Author · 2023', full: null })
  assert.equal(byline(null, 2023).text, '2023')
  assert.equal(byline(' ', null).text, '')
})

test('byline: long authors are cut at a word, keep the year, and the whole text stays reachable', () => {
  const long = Array.from({ length: 40 }, (_, i) => `Author Number${i}`).join(', ')
  const b = byline(long, 2015)
  assert.match(b.text, /\w… · 2015$/)
  assert.ok(b.text.length < 175)
  assert.equal(b.full, long)
})

test('no abstract: "beside" only when the page is beside', () => {
  assert.equal(noAbstractLine('none', true, 'pages'), 'No abstract could be read from the text. The first page is beside.')
  assert.match(noAbstractLine('none', false, 'pages'), /Source shows the first page\.$/)
  assert.equal(noAbstractLine('none', false, 'text-only'), 'No abstract could be read from the text.')
  assert.match(noAbstractLine('no_text', false, 'unavailable'), /not on disk/)
})

// ROADMAP 120: the page says which values the user wrote.
test('what the user wrote is named, and nothing is said when it is all the document\'s own', () => {
  assert.equal(editedLine([]), null)
  assert.equal(editedLine(['title']), 'You wrote the title. A re-run keeps it.')
  assert.equal(editedLine(['authors']), 'You wrote the authors. A re-run keeps them.')
  assert.equal(
    editedLine(['title', 'authors', 'year']),
    'You wrote the title, the authors and the year. A re-run keeps them.',
  )
})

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

test('the line: the check, what was found, and how many notes Details has', () => {
  assert.equal(foundLine('healthy', current({})), 'Healthy · 1,052 references · 1 figure · 3 tables')
  assert.match(foundLine('marginal', current({}, 1)), /^Marginal .* · 1 note in Details$/)
  assert.match(foundLine('healthy', current({}, 2)), / · 2 notes in Details$/)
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
