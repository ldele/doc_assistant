import assert from 'node:assert/strict'
import test from 'node:test'

import type { LibraryDocument } from '../core/types/library.ts'
import { knownWords, ownUnits, suggestWords, wordKey } from './keywordEdits.ts'
import { filterDocs, familyCanonicalMap, familyUnitsOf, keywordFacets, splitOwnFacets, unitDocCounts } from './library.ts'

const doc = (id: string, own: string[], found: string[]): LibraryDocument =>
  ({ id, filename: `${id}.pdf`, title: null, authors: null, own_keywords: own, keywords: [...own, ...found] }) as unknown as LibraryDocument

const DOCS = [
  doc('a', ['LSTM'], ['attention', 'wsj']),
  doc('b', [], ['LSTM', 'alignment', 'realign']),
  doc('c', [], ['attention', 'alignment']),
]

test('capitals and extra spaces make no second word', () => {
  assert.equal(wordKey('  Neural   Machine Translation '), 'neural machine translation')
  assert.equal(wordKey('ÉPOQUE'), wordKey('époque'))
})

test('a word is known once, with its papers and whether a person wrote it', () => {
  const lstm = knownWords(DOCS).find((w) => w.key === 'lstm')
  assert.deepEqual(lstm, { word: 'LSTM', key: 'lstm', papers: 2, own: true })
})

test('offers: what starts with it before what holds it, and nothing for nothing', () => {
  const known = knownWords(DOCS)
  assert.deepEqual(suggestWords(known, 'ALIGN').map((w) => w.word), ['alignment', 'realign'])
  assert.deepEqual(suggestWords(known, '  '), [])
  assert.deepEqual(suggestWords(known, 'align', new Set(['alignment'])).map((w) => w.word), ['realign'])
  assert.equal(suggestWords(known, 'a', new Set(), 1).length, 1)
})

test("offers: the person's own words first, but the exact word before all", () => {
  const known = knownWords([doc('a', ['graph theory'], ['graph']), doc('b', [], ['graph', 'graphs'])])
  assert.deepEqual(suggestWords(known, 'grap').map((w) => w.word), ['graph theory', 'graph', 'graphs'])
  assert.equal(suggestWords(known, 'graph')[0]?.word, 'graph')
})

test("the filter lists the person's word on top, on one paper too, and folds the app's rare ones", () => {
  const docs = [doc('a', ['mine'], ['attention', 'wsj']), doc('b', [], ['attention'])]
  const split = splitOwnFacets(keywordFacets(docs, []), ownUnits(docs, new Map()), unitDocCounts(docs))
  assert.deepEqual(split.own.map((f) => f.value), ['mine'])
  assert.deepEqual(split.common.map((f) => f.value), ['attention'])
  assert.deepEqual(split.rare.map((f) => f.value), ['wsj'])
})

test("with only rare words of the app's they are folded once there is one of yours, listed before", () => {
  const with_ = [doc('a', ['mine'], ['wsj'])]
  const folded = splitOwnFacets(keywordFacets(with_, []), ownUnits(with_, new Map()), unitDocCounts(with_))
  assert.deepEqual([folded.common.length, folded.rare.length], [0, 1])
  const without = [doc('a', [], ['wsj'])]
  const listed = splitOwnFacets(keywordFacets(without, []), new Set(), unitDocCounts(without))
  assert.deepEqual([listed.common.length, listed.rare.length], [1, 0])
})

test('a word that is a form of a concept is counted under the concept, and is still yours', () => {
  const canonicalOf = familyCanonicalMap([
    { id: 'c', canonical: 'Recurrent network', aliases: ['lstm'], doc_count: 0, graph_include: true } as never,
  ])
  assert.deepEqual([...ownUnits(DOCS, canonicalOf)], ['Recurrent network'])
  const facets = keywordFacets(DOCS, [], familyUnitsOf(canonicalOf))
  const split = splitOwnFacets(facets, ownUnits(DOCS, canonicalOf), unitDocCounts(DOCS, familyUnitsOf(canonicalOf)))
  assert.deepEqual(split.own.map((f) => [f.value, f.count]), [['Recurrent network', 2]])
})

test("the Library's search finds a person's word and not the app's", () => {
  assert.deepEqual(filterDocs(DOCS, 'lstm').map((d) => d.id), ['a'])
  assert.deepEqual(filterDocs(DOCS, 'wsj'), [])
})
