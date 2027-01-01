import assert from 'node:assert/strict'
import { test } from 'node:test'

import type { DocumentReference } from '../core/types'
import { listNote, printedText, referenceRow, webButton, numberGaps } from './references.ts'

const ref = (o: Partial<DocumentReference> = {}): DocumentReference => ({
  raw_text: null,
  number: null,
  title: null,
  authors: null,
  year: null,
  venue: null,
  doi: null,
  arxiv_id: null,
  split: true,
  web_kind: null,
  web_url: null,
  document_id: null,
  filename: null,
  library_title: null,
  ...o,
})

test('a full entry has every part in its place', () => {
  const row = referenceRow(
    ref({ number: '3', authors: 'A. One, B. Two', year: 2017, title: 'A title', venue: 'ICLR' }),
    false,
  )
  assert.deepEqual(row, {
    number: '3',
    byline: 'A. One, B. Two · 2017',
    allAuthors: null,
    title: 'A title',
    venue: 'ICLR',
    text: null,
  })
})

test('a missing part leaves no gap, no stray separator and no empty text', () => {
  assert.equal(referenceRow(ref({ title: 'T', year: 2017 }), false).byline, '2017')
  assert.equal(referenceRow(ref({ title: 'T', authors: 'A. One' }), false).byline, 'A. One')
  assert.equal(referenceRow(ref({ title: 'T', authors: '  ' }), false).byline, null)
  assert.equal(referenceRow(ref({ title: 'T', venue: ' ' }), false).venue, null)
})

test('an entry that did not come apart shows its own text and nothing half read', () => {
  const row = referenceRow(
    ref({ number: '15', split: false, title: 'of The 32nd', raw_text: '[15] _of The 32nd_ ICML, `x`' }),
    false,
  )
  assert.equal(row.text, 'of The 32nd ICML, x')
  assert.equal(row.title, null)
  assert.equal(row.number, '15')
})

test('a reference in the library keeps the document title, however its text came apart', () => {
  const row = referenceRow(
    ref({ split: false, raw_text: 'x', document_id: 'd', library_title: 'Attention Is All You Need' }),
    false,
  )
  assert.equal(row.title, 'Attention Is All You Need')
  assert.equal(row.text, null)
})

test('as printed shows the text of every entry that has one', () => {
  assert.equal(referenceRow(ref({ title: 'T', raw_text: 'A. One. T. 2017.' }), true).text, 'A. One. T. 2017.')
  assert.equal(referenceRow(ref({ title: 'T' }), true).title, 'T')
})

test('the printed text loses the marks of italics and its number, never a letter of a name', () => {
  assert.equal(printedText(ref({ number: 'GJS+19', raw_text: '[GJS[+] 19] A. One. _T_.' })), 'A. One. T.')
  assert.equal(printedText(ref({ raw_text: '[2] A' })), '[2] A') // not read as its number: kept
  assert.equal(printedText(ref({ raw_text: 'the load_data function' })), 'the load_data function')
})

test('hundreds of authors are cut, and the whole list is kept for the hover text', () => {
  const authors = Array.from({ length: 300 }, (_, i) => `A. Author${i}`).join(', ')
  const row = referenceRow(ref({ title: 'T', authors, year: 2020 }), false)
  assert.match(row.byline ?? '', /^A\. Author0, .*Author\d+… · 2020$/)
  assert.ok((row.byline ?? '').length < 180)
  assert.equal(row.allAuthors, authors)
})

test('the web button says where it goes', () => {
  const doi = webButton(ref({ title: 'T', web_kind: 'doi', web_url: 'https://doi.org/10.1/x' }))
  assert.equal(doi?.label, 'DOI')
  assert.equal(doi?.hover, 'Open doi.org/10.1/x in your browser')
  assert.equal(doi?.name, 'DOI: find on the web, T')
  const search = webButton(
    ref({ title: 'T', web_kind: 'search', web_url: 'https://scholar.google.com/scholar?q=T' }),
  )
  assert.match(search?.hover ?? '', /scholar\.google\.com/)
  assert.equal(webButton(ref({ title: 'T' })), null)
})

test('the note under the list counts what is left out and what is not split', () => {
  assert.equal(listNote(20, 20, 0), "Read from the document's own list, in its order.")
  assert.match(listNote(2400, 1000, 2), /^Showing 1,000 of 2,400, .* 2 entries could not be split/)
  assert.match(listNote(3, 3, 1), /1 entry could not be split/)
})

test('a skipped number is said between the two entries, and a misread one is not', () => {
  const at = (...v: (string | null)[]) => [...numberGaps(v)]
  assert.deepEqual(at('6', '7', '9', '10'), [[2, 'The numbers go from 7 to 9. An entry may be missing here.']])
  assert.deepEqual(at('6', '9'), [[1, 'The numbers go from 6 to 9. Entries may be missing here.']])
  assert.deepEqual(at('1', '2', '3'), [])
  assert.deepEqual(at('7', '2019', '8', '9'), [], 'a year read as a number')
  assert.deepEqual(at('41', '42', '1', '2'), [], 'the next chapter counts again')
  assert.deepEqual(at('AS17', 'BK20', null), [], 'keys are not counted')
})
