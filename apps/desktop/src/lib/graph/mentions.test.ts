import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { ConceptMentions, MentionPlace } from '../core/types'
import { graphCountNote, mentionReason, mentionSummary, placesByRole, plain } from './mentions.ts'

const place = (over: Partial<MentionPlace>): MentionPlace => ({
  chunk_key: 'd:p1',
  role: 'counts',
  how: 'form',
  before: '',
  text: 'MIPS',
  after: '',
  detail: '',
  other_label: null,
  ...over,
})

test('a reason names what it rests on', () => {
  assert.equal(
    mentionReason(place({ how: 'short_form', detail: 'maximum inner product search' })),
    'short form of maximum inner product search',
  )
  assert.equal(
    mentionReason(place({ how: 'in_longer', other_label: 'language model' })),
    'part of a longer concept: language model',
  )
})

test('places keep their role, and the full count beside the ones sent', () => {
  const doc = { document_id: 'd', counted: 90, proposed: 1, apart: 0, places: [place({}), place({ role: 'proposes' })] }
  assert.deepEqual(placesByRole(doc).map((g) => [g.role, g.total, g.places.length]), [
    ['counts', 90, 1],
    ['proposes', 1, 1],
  ])
})

test('the summary says when only some of the documents were read', () => {
  const m: ConceptMentions = {
    concept_id: 'c',
    label: 'x',
    documents: [{ document_id: 'd', counted: 3, proposed: 0, apart: 2, places: [] }],
    found: [
      { role: 'counts', how: 'form', places: 3 },
      { role: 'proposes', how: 'words_apart', places: 4 },
      { role: 'proposes', how: 'in_references', places: 5 },
      { role: 'apart', how: 'cited_author', places: 2 },
    ],
    offset: 0,
    page_size: 20,
    documents_using: 1,
    index_missing: false,
  }
  assert.equal(mentionSummary(m), '3 mentions in 1 document · 4 possible · 5 in reference lists · 2 set apart')
  assert.equal(graphCountNote(m, 1), '')
  assert.equal(graphCountNote(m, 0), 'The graph counted 0 documents when it was last built.')
  assert.equal(graphCountNote({ ...m, documents_using: 45 }, 9), '')
  assert.match(mentionSummary({ ...m, documents_using: 45 }), /in 20 of the 45 documents that use it$/)
})

test('text is shown on one line without markdown', () => {
  assert.equal(plain('the **dense**\nretrieval <br>of <!-- page:3 --> _it_'), 'the dense retrieval of it')
})
