// Tests for the re-run control's arithmetic (ADR-048).
//
// The cost statement is the load-bearing one. The parts span four orders of magnitude, so the
// summary must quote the ceiling rather than an average — an average describes none of them, and
// the user pressing the button is deciding whether they can afford the worst case.

import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  changedBlocks,
  costSummary,
  needsConfirmation,
  orderedParts,
  outcomeWord,
  rerunLabel,
  rerunLine,
  selectionLabel,
} from './reingest.ts'
import type { DocumentRerun, ReingestOptions, ReingestPart } from '../core/types/library.ts'

const part = (id: string, cost: string, moves = false): ReingestPart => ({
  id,
  label: id,
  blurb: '',
  cost,
  moves_identity: moves,
})

// Registry order is cheapest-first, exactly as the server serves it.
const OPTIONS: ReingestOptions = {
  parts: [
    part('metadata', 'instant'),
    part('figures', 'a few seconds'),
    part('references', 'about 10 seconds'),
    part('text', '30 seconds to a few minutes', true),
  ],
  corpus_wide: ['Connections'],
}

test('selection is reported in registry order, not click order', () => {
  const picked = orderedParts(OPTIONS, new Set(['text', 'metadata']))
  assert.deepEqual(
    picked.map((p) => p.id),
    ['metadata', 'text'],
  )
})

test('no options loaded yet is an empty selection, not a crash', () => {
  assert.deepEqual(orderedParts(null, new Set(['text'])), [])
})

test('only an identity-moving part asks for confirmation', () => {
  assert.equal(needsConfirmation(orderedParts(OPTIONS, new Set(['metadata', 'references']))), false)
  assert.equal(needsConfirmation(orderedParts(OPTIONS, new Set(['metadata', 'text']))), true)
})

test('the cost quoted is the ceiling, never an average', () => {
  const summary = costSummary(orderedParts(OPTIONS, new Set(['metadata', 'text'])), 1)
  assert.match(summary, /30 seconds to a few minutes/)
  assert.doesNotMatch(summary, /instant/, 'quoting the cheapest part would understate the run')
})

test('a single cheap part is quoted plainly, with no "slowest part" hedge', () => {
  const summary = costSummary(orderedParts(OPTIONS, new Set(['metadata'])), 1)
  assert.match(summary, /instant/)
  assert.doesNotMatch(summary, /slowest/)
})

test('the document count is stated separately, because row 21 multiplies it', () => {
  assert.match(costSummary(orderedParts(OPTIONS, new Set(['text'])), 1), /^1 document/)
  const many = costSummary(orderedParts(OPTIONS, new Set(['text'])), 12)
  assert.match(many, /^12 documents/)
  assert.match(many, /each/, 'a multi-document run must say the cost is per document')
})

test('the sentence is built around the cost phrase, not prefixed onto it', () => {
  // The costs are whole phrases already ('instant', 'about 10 seconds'), so a naive
  // `about ${cost}` produced "about instant, per document." — caught by driving the real dialog.
  assert.equal(costSummary(orderedParts(OPTIONS, new Set(['metadata'])), 1), '1 document · instant.')
  assert.doesNotMatch(costSummary(orderedParts(OPTIONS, new Set(['references'])), 1), /about about/)
})

test('an empty selection says so rather than quoting a cost', () => {
  assert.equal(costSummary([], 3), 'Nothing selected.')
  assert.equal(costSummary(orderedParts(OPTIONS, new Set(['text'])), 0), 'No documents selected.')
})

test('one document is named by its title, else its file name', () => {
  assert.equal(rerunLabel({ title: 'On Growth', filename: 'growth.pdf' }), 'On Growth')
  assert.equal(rerunLabel({ title: null, filename: 'growth.pdf' }), 'growth.pdf')
  // A row not in the list yet still names something.
  assert.equal(rerunLabel(null), 'This document')
})

test('a selection is named by its count', () => {
  assert.equal(selectionLabel(1), '1 document')
  assert.equal(selectionLabel(12), '12 documents')
})

// ROADMAP 121: the dialog closes when a re-run starts, so the document page is what says where it is.

function doc(over: Partial<DocumentRerun>): DocumentRerun {
  return { document_id: 'd', live: null, report: null, ...over }
}

test('a document says its re-run waits, runs, or never started', () => {
  assert.equal(rerunLine(null), null)
  assert.equal(rerunLine(doc({})), null)
  const at = (state: 'waiting' | 'running' | 'not_started' | 'failed', ahead = 0, detail: string | null = null) =>
    rerunLine(doc({ live: { state, ahead, detail } }))
  assert.deepEqual(at('waiting', 1), {
    text: 'Re-run waiting in the indexing list: 1 item runs first.',
    warn: false,
    busy: true,
  })
  assert.match(at('waiting', 1200)!.text, /1,200 items run first/)
  assert.equal(at('running')!.busy, true)
  assert.match(at('not_started')!.text, /did not start/)
  assert.equal(at('failed', 0, 'disk full')!.text, 'The re-run failed: disk full')
})

test('a report says what went wrong, and says nothing when all went well', () => {
  const part = (label: string, status: string) => ({ part: label.toLowerCase(), label, status, detail: 'x' })
  const report = (finished_at: string | null, outcomes: ReturnType<typeof part>[]) =>
    rerunLine(doc({ report: { started_at: '2026-12-24T10:00:00Z', finished_at, parts: [], outcomes } }))
  assert.equal(report('2026-12-24T10:01:00Z', [part('Metadata', 'ok'), part('Figures', 'skipped')]), null)
  assert.equal(
    report('2026-12-24T10:01:00Z', [part('Metadata', 'error'), part('References', 'error')])!.text,
    'The last re-run failed for Metadata, References.',
  )
  // The engine stopped in the middle: the row it left has no end, and nothing is running.
  assert.match(report(null, [])!.text, /did not finish/)
})

test('a report line is never told by its colour alone', () => {
  assert.deepEqual(['ok', 'skipped', 'error'].map(outcomeWord), ['Done', 'Skipped', 'Failed'])
})

test('only the blocks a re-run changed are read again', () => {
  assert.deepEqual(changedBlocks(['metadata', 'checks']), { figures: false, references: false, chunks: false })
  assert.deepEqual(changedBlocks(['references']), { figures: false, references: true, chunks: false })
  assert.deepEqual(changedBlocks(['text']), { figures: true, references: true, chunks: true })
})
