import { test } from 'node:test'
import assert from 'node:assert/strict'

import { cutAtWord } from './fitTitle.ts'

/** Every character one wide, so a width is a number of characters. */
const measure = (s: string): number => [...s].length
const TITLE = 'What is a Neural Turing Machine and how does it use memory?'

test('a title that fits is left alone', () => {
  assert.equal(cutAtWord(TITLE, 200, measure), TITLE)
  assert.equal(cutAtWord('', 10, measure), '')
})

test('the room for "…" counts: a last word that fills the line goes whole', () => {
  // 31 characters end on "Machine"; there is no room left for the ellipsis after it.
  assert.equal(cutAtWord(TITLE, 31, measure), 'What is a Neural Turing…')
  assert.equal(cutAtWord(TITLE, 32, measure), 'What is a Neural Turing Machine…')
})

test('at every width the cut fits and ends on a whole word', () => {
  const words = TITLE.split(' ')
  for (let w = 5; w < TITLE.length; w++) {
    const cut = cutAtWord(TITLE, w, measure)
    assert.ok(measure(cut) <= w, `${w}: ${cut}`)
    assert.deepEqual(cut.slice(0, -1).split(' '), words.slice(0, cut.split(' ').length), `${w}: ${cut}`)
  }
})

test('a comma before the cut goes, and a first word too long is left to the style', () => {
  assert.equal(cutAtWord('Explain recurrence, and what it costs', 21, measure), 'Explain recurrence…')
  assert.equal(cutAtWord('Pneumonoultramicroscopic silicosis', 10, measure), 'Pneumonoultramicroscopic silicosis')
})
