import { test } from 'node:test'
import assert from 'node:assert/strict'

import type { ExtractionRecord, ReadingSection } from '../core/types/extractionRecord.ts'
import { factLines, fixFor, readingLine, recordView, whenLine } from './extractionRecord.ts'

const NOT_READ: ReadingSection = {
  recorded: false,
  hyphens_kept: 0,
  hyphens_from_words: 0,
  pages_read_again: [],
  figure_texts: 0,
  running_lines: 0,
  running_line_removals: 0,
  examples: { hyphens_kept: [], running_lines: [] },
  error: null,
}

function rec(over: Partial<ExtractionRecord> = {}): ExtractionRecord {
  return {
    created_at: '2026-11-27T16:52:00',
    run_kind: 'index',
    states: { references: 'found', figures: 'found', tables: 'partial' },
    stale: false,
    text: { pages: 28, chars: 90000, empty_pages: [], reading: NOT_READ },
    metadata: { title: true, authors: false, year: true, doi: true },
    references: { heading: true, entries: 65, without_year: 1, matched: 4, numbered: true, cited_up_to: 65, newest_years: [2020, 2019], replaced: null, notes: [], seconds: 0.1, reason: null, carried_from: null },
    figures: { found: 8, cropped: 8, with_caption: 5, caption_only: 2, seconds: 0.5, reason: null, carried_from: null },
    tables: { extracted: 1, pages_naming_a_table: [6, 8], pages_without_one: [8], uncertain_pages: [], seconds: 1.3, reason: null },
    warnings: [],
    summary: '',
    ...over,
  }
}

test('each warning offers the fix that addresses it, and empty pages offer none', () => {
  assert.deepEqual(fixFor({ id: 'references_none', text: '' }), { kind: 'rerun', parts: ['references'] })
  assert.deepEqual(fixFor({ id: 'figures_uncaptioned', text: '' }), { kind: 'rerun', parts: ['figures'] })
  // Running figures again cannot bring a description back.
  assert.equal(fixFor({ id: 'figures_descriptions_dropped', text: '' }), null)
  assert.equal(fixFor({ id: 'references_fewer_than_before', text: '' }), null)
  assert.deepEqual(fixFor({ id: 'tables_missed', text: '' }), { kind: 'rerun', parts: ['text'] })
  assert.deepEqual(fixFor({ id: 'metadata_missing', text: '' }), { kind: 'metadata' })
  // A year earlier than its references is fixed in the metadata editor, not by a re-run.
  assert.deepEqual(fixFor({ id: 'year_before_references', text: '' }), { kind: 'metadata' })
  assert.deepEqual(fixFor({ id: 'title_not_on_first_page', text: '' }), { kind: 'metadata' })
  for (const id of ['year_disagrees', 'authors_disagree', 'doi_disagrees']) {
    assert.deepEqual(fixFor({ id, text: '' }), { kind: 'rerun', parts: ['metadata'] })
  }
  // A title that is page text is fixed by re-reading the metadata, which now skips it.
  assert.deepEqual(fixFor({ id: 'title_is_boilerplate', text: '' }), { kind: 'rerun', parts: ['metadata'] })
  assert.equal(fixFor({ id: 'text_empty_pages', text: '' }), null)
})

test('never recorded, stale and current are three different views', () => {
  assert.equal(recordView(undefined).kind, 'loading')
  assert.equal(recordView(null).kind, 'never')
  assert.equal(recordView({ document_id: 'd', record: null }).kind, 'never')
  assert.equal(recordView({ document_id: 'd', record: rec({ stale: true }) }).kind, 'stale')
  assert.equal(recordView({ document_id: 'd', record: rec() }).kind, 'current')
})

test('the dated line says whether indexing or a re-run wrote it, in UTC read as local', () => {
  assert.match(whenLine(rec()), /^Recorded when this document was indexed, 27 Nov 2026 at \d\d:\d\d\.$/)
  assert.match(whenLine(rec({ run_kind: 'rerun' })), /was last re-run/)
})

test('the fact lines follow the drawing and a pass that did not run says why', () => {
  assert.deepEqual(factLines(rec()), [
    { label: 'References', text: '65 references found · 1 without a year · 4 of them in your library' },
    { label: 'Figures', text: '8 figures found · 5 with a caption · 2 found by their caption only' },
    { label: 'Tables', text: '1 extracted · 2 pages name a table' },
    { label: 'Metadata', text: 'title, year, DOI found · no authors' },
  ])
  const epub = factLines(
    rec({
      states: { references: 'none_found', figures: 'skipped', tables: 'skipped' },
      references: { ...rec().references, heading: false, entries: 0 },
      figures: { ...rec().figures, reason: 'figure detection is PDF-only' },
      tables: { ...rec().tables, reason: 'tables are read from PDFs only' },
    }),
  )
  assert.deepEqual(epub.slice(0, 3).map((l) => l.text), [
    'none found',
    'figure detection is PDF-only',
    'tables are read from PDFs only',
  ])
})

test('the reading says what it changed, and nothing for a record written before it', () => {
  assert.equal(readingLine(NOT_READ), null)
  const read = { ...NOT_READ, recorded: true }
  assert.equal(readingLine(read), 'read as extracted, nothing changed')
  assert.equal(
    readingLine({ ...read, hyphens_kept: 12, running_lines: 1, running_line_removals: 14, figure_texts: 8, pages_read_again: [26] }),
    '12 hyphens kept · 1 running line and 8 figure texts left out · page 26 read again',
  )
  assert.equal(
    readingLine({ ...read, hyphens_kept: 12, hyphens_from_words: 5 }),
    '12 hyphens kept (5 inferred)',
  )
  assert.match(readingLine({ ...read, error: 'OSError: x' }) ?? '', /^read as extracted \(the reading failed/)
  const lines = factLines(rec({ text: { pages: 9, chars: 1, empty_pages: [], reading: { ...read, hyphens_kept: 3 } } }))
  assert.deepEqual(lines[3], { label: 'Text', text: '3 hyphens kept' })
})
