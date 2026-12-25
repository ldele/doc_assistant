// Tests for the family grouping layer (PR-2.5). Until now this layer was **entirely
// unexercised**: `familyCanonicalMap` / `familyUnitsOf` / `facetFilter` composition is what makes
// a family behave as one facet unit, and D5 (a live selection stranded by a family write) lived
// squarely inside it.
//
// Runner: node's built-in `node:test` with native TypeScript stripping — no new dependency, no
// config. `npm test` from apps/desktop.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  tileFormat,
  blockPreview,
  metaLine,
  collectionLabel,
  docsFor,
  sameCollection,
  facetFilter,
  familyCanonicalMap,
  familyUnitsOf,
  filterByQuery,
  keywordFacets,
  orderedUnits,
  remapSelection,
  deletionLosses,
  formToAdd,
  graphVocabulary,
  markKey,
  memberBreadth,
  nextBreadth,
  shownBreadth,
  splitInheritedFamilies,
  referenceLabel,
  splitRareFacets,
  termFamilies,
  unitDocCounts,
  withoutKey,
} from './library.ts'
import type {
  DocumentReference,
  KeywordFamily,
  KeywordFamilyDeletion,
  LibraryDocument,
} from '../core/types/index.ts'

const family = (
  canonical: string,
  aliases: string[],
  doc_count = 0,
  graph_include = false,
): KeywordFamily => ({ id: canonical, canonical, aliases, doc_count, graph_include }) as KeywordFamily

const doc = (id: string, keywords: string[]): LibraryDocument =>
  ({ id, filename: `${id}.pdf`, keywords }) as unknown as LibraryDocument

const DOCS = [
  doc('a', ['llm', 'retrieval']),
  doc('b', ['llms']),
  doc('c', ['llm', 'llms']),
  doc('d', ['retrieval']),
]
const FAMILIES = [family('Large language model', ['llm', 'llms'])]

// --- the grouping layer ---------------------------------------------------------------------- //

test('familyCanonicalMap maps every member *and* the canonical, case-insensitively', () => {
  const map = familyCanonicalMap(FAMILIES)
  assert.equal(map.get('llm'), 'Large language model')
  assert.equal(map.get('llms'), 'Large language model')
  assert.equal(map.get('large language model'), 'Large language model')
  assert.equal(map.get('retrieval'), undefined)
})

test('familyUnitsOf collapses members to one unit and dedupes', () => {
  const unitsOf = familyUnitsOf(familyCanonicalMap(FAMILIES))
  assert.deepEqual(unitsOf(DOCS[2]!).sort(), ['Large language model'])
  assert.deepEqual(unitsOf(DOCS[0]!).sort(), ['Large language model', 'retrieval'])
})

test('an empty family map leaves the raw keywords untouched (the no-families path)', () => {
  const unitsOf = familyUnitsOf(familyCanonicalMap([]))
  for (const d of DOCS) assert.deepEqual(unitsOf(d).sort(), [...d.keywords].sort())
})

test('facetFilter over family units returns the union of the members', () => {
  const unitsOf = familyUnitsOf(familyCanonicalMap(FAMILIES))
  const hits = facetFilter(DOCS, ['Large language model'], unitsOf)
  assert.deepEqual(
    hits.map((d) => d.id),
    ['a', 'b', 'c'],
  )
})

test('AND semantics still narrow across a family and a plain keyword', () => {
  const unitsOf = familyUnitsOf(familyCanonicalMap(FAMILIES))
  const hits = facetFilter(DOCS, ['Large language model', 'retrieval'], unitsOf)
  assert.deepEqual(
    hits.map((d) => d.id),
    ['a'],
  )
})

test('the family is one chip whose count is the union, not one chip per member', () => {
  const unitsOf = familyUnitsOf(familyCanonicalMap(FAMILIES))
  const facets = keywordFacets(DOCS, [], unitsOf)
  assert.deepEqual(
    facets.map((f) => f.value).sort(),
    ['Large language model', 'retrieval'],
  )
  assert.equal(facets.find((f) => f.value === 'Large language model')?.count, 3)
})

// --- D5: a live selection survives a family write ---------------------------------------------- //

test('D5: grouping a selected keyword re-points the selection at the new family', () => {
  const after = remapSelection(['llm'], familyCanonicalMap(FAMILIES), DOCS)
  assert.deepEqual(after, ['Large language model'])
  assert.equal(facetFilter(DOCS, after, familyUnitsOf(familyCanonicalMap(FAMILIES))).length, 3)
})

test('D5: selecting two members of the same family collapses to one unit, not a dead AND', () => {
  const after = remapSelection(['llm', 'llms'], familyCanonicalMap(FAMILIES), DOCS)
  assert.deepEqual(after, ['Large language model'])
})

test('D5: deleting the family drops the now-nonexistent canonical from the selection', () => {
  const after = remapSelection(['Large language model'], familyCanonicalMap([]), DOCS)
  assert.deepEqual(after, [])
})

test('D5: an unaffected selection is left exactly as it was', () => {
  assert.deepEqual(remapSelection(['retrieval'], familyCanonicalMap(FAMILIES), DOCS), ['retrieval'])
  assert.deepEqual(remapSelection([], familyCanonicalMap(FAMILIES), DOCS), [])
})

// --- PR-2.6 / D6: tiles render family *units*, so a family selection can actually match --------- //

test('D6: a family selection matches nothing against raw keywords — the shipped bug', () => {
  const tile = doc('c', ['llm', 'llms'])
  const selection = ['Large language model']

  // What DocumentGrid did: `activeKeywords.includes(rawKeyword)`.
  assert.equal(
    tile.keywords.some((k) => selection.includes(k)),
    false,
  )
  // Same tile through the family units the grid now renders.
  const units = familyUnitsOf(familyCanonicalMap(FAMILIES))(tile)
  assert.deepEqual(units, ['Large language model'])
  assert.equal(
    units.some((u) => selection.includes(u)),
    true,
  )
})

test('D6: the selected unit is floated to the front so the `+N` cap cannot hide it', () => {
  const units = ['alpha', 'beta', 'Large language model', 'gamma']
  assert.deepEqual(orderedUnits(units, ['Large language model']), [
    'Large language model',
    'alpha',
    'beta',
    'gamma',
  ])
})

test('orderedUnits is a no-op without a selection, or when nothing matches', () => {
  const units = ['alpha', 'beta']
  assert.equal(orderedUnits(units, []), units, 'the no-facets path returns the same array')
  assert.deepEqual(orderedUnits(units, ['gamma']), units)
})

test('orderedUnits keeps every unit — it orders, it never filters', () => {
  const units = ['alpha', 'beta', 'gamma']
  assert.deepEqual([...orderedUnits(units, ['beta'])].sort(), [...units].sort())
})

test('a family collapses several raw keywords into one chip, freeing the tile chip budget', () => {
  const unitsOf = familyUnitsOf(familyCanonicalMap([family('Connectome', ['connectomes', 'connectomics'])]))
  const tile = doc('x', ['connectome', 'connectomes', 'connectomics', 'mouse'])
  assert.deepEqual(unitsOf(tile).sort(), ['Connectome', 'mouse'])
})

// --- PR-2.7: the rare tail (F4), inherited vocabulary (F3), picker search (F3) ------------------ //

const facet = (value: string, selected = false) => ({ value, count: 0, selected, available: true })

test('unitDocCounts counts documents per unit, not occurrences', () => {
  const counts = unitDocCounts(DOCS)
  assert.equal(counts.get('llm'), 2)
  assert.equal(counts.get('retrieval'), 2)
  assert.equal(counts.get('llms'), 2)
})

test('unitDocCounts is family-aware when given the family accessor', () => {
  const counts = unitDocCounts(DOCS, familyUnitsOf(familyCanonicalMap(FAMILIES)))
  assert.equal(counts.get('Large language model'), 3, 'the union of llm + llms')
  assert.equal(counts.get('llm'), undefined)
})

test('F4: a 1-doc keyword is demoted, a 2-doc keyword is not', () => {
  const counts = new Map([
    ['common', 5],
    ['pair', 2],
    ['mathrm', 1],
    ['va1v', 1],
  ])
  const { common, rare } = splitRareFacets(
    [facet('common'), facet('pair'), facet('mathrm'), facet('va1v')],
    counts,
  )
  assert.deepEqual(
    common.map((f) => f.value),
    ['common', 'pair'],
  )
  assert.deepEqual(
    rare.map((f) => f.value),
    ['mathrm', 'va1v'],
  )
})

test('F4: a selected facet is never demoted — it has to stay unselectable-from', () => {
  const counts = new Map([['rare-but-selected', 1], ['common', 4]])
  const { common, rare } = splitRareFacets(
    [facet('rare-but-selected', true), facet('common')],
    counts,
  )
  assert.deepEqual(
    common.map((f) => f.value),
    ['rare-but-selected', 'common'],
  )
  assert.deepEqual(rare, [])
})

test('F4: when every facet is rare, nothing is demoted (honest-empty)', () => {
  const counts = new Map([['a', 1], ['b', 1]])
  const { common, rare } = splitRareFacets([facet('a'), facet('b')], counts)
  assert.equal(common.length, 2, 'a small collection must not collapse to an empty list')
  assert.deepEqual(rare, [])
})

test('F4: an unknown unit counts as 0 docs and is demoted', () => {
  const { rare } = splitRareFacets([facet('ghost'), facet('real')], new Map([['real', 9]]))
  assert.deepEqual(
    rare.map((f) => f.value),
    ['ghost'],
  )
})

test('F3: a 0-member 0-doc concept is inherited vocabulary, not a family', () => {
  const { real, inherited } = splitInheritedFamilies([
    family('Large language model', ['llm', 'llms'], 3),
    family('BERT', [], 0),
    family('Cited but memberless', [], 4),
  ])
  assert.deepEqual(
    real.map((f) => f.canonical),
    ['Large language model', 'Cited but memberless'],
    'a memberless concept that still matches documents still partitions the grid — measured on the real corpus: 12 collapse synonyms, 10 are single-label with docs, only 4 are inert',
  )
  assert.deepEqual(
    inherited.map((f) => f.canonical),
    ['BERT'],
  )
})

test('F3: filterByQuery is a case-insensitive substring match, empty query = identity', () => {
  const items = ['ImageNet', 'imagenette', 'BM25']
  assert.equal(filterByQuery(items, '', (s) => s), items)
  assert.deepEqual(filterByQuery(items, 'imagenet', (s) => s), ['ImageNet', 'imagenette'])
  assert.deepEqual(filterByQuery(items, 'bm', (s) => s), ['BM25'])
  assert.deepEqual(filterByQuery(items, 'zzz', (s) => s), [])
})

// --- Chunks list: the line that stands for a collapsed parent block ----------------------

test('blockPreview strips the markdown decoration that carries nothing at one line wide', () => {
  // Real shape from this corpus: parent_text starts "## **Knowledge Graphs Meet Graph Neural…".
  assert.equal(
    blockPreview('## **Knowledge Graphs Meet Graph Neural Networks**', 90),
    'Knowledge Graphs Meet Graph Neural Networks',
  )
  assert.equal(blockPreview('>  quoted   line\n\nwith  gaps', 90), 'quoted line with gaps')
})

test('blockPreview truncates at a word boundary — a mid-word cut reads as corruption', () => {
  const out = blockPreview('the quick brown fox jumps over the lazy dog', 20)
  assert.equal(out, 'the quick brown fox…')
  assert.ok(!out.includes('jum'))
})

test('blockPreview falls back to a hard cut when one word exceeds the budget', () => {
  assert.equal(blockPreview('supercalifragilisticexpialidocious', 10), 'supercalif…')
})

test('blockPreview handles an empty or missing block without throwing', () => {
  assert.equal(blockPreview(null), '')
  assert.equal(blockPreview('   '), '')
})

// --- References block: how a half-parsed reference is labelled --------------------------
// Every field of an extracted reference can be null (243 of this corpus's 4,374 rows parsed
// no title), and each one still has to render as *something* — an empty bullet in a
// bibliography reads as a bug, not as a reference the regex could not parse.

const ref = (o: Partial<DocumentReference> = {}): DocumentReference => ({
  raw_text: null,
  title: null,
  authors: null,
  year: null,
  doi: null,
  document_id: null,
  filename: null,
  library_title: null,
  ...o,
})

test('references: the owned document’s own title wins over the parsed one', () => {
  // The parsed title is regex output; the library title is the only one the app vouches for.
  assert.equal(
    referenceLabel(ref({ library_title: 'Attention Is All You Need', title: 'attention is al' })),
    'Attention Is All You Need',
  )
})

test('references: falls back title → raw line → doi, and blanks do not count as a label', () => {
  assert.equal(referenceLabel(ref({ title: 'A parsed title' })), 'A parsed title')
  assert.equal(referenceLabel(ref({ title: '   ', raw_text: '[7] Smith et al.' })), '[7] Smith et al.')
  assert.equal(referenceLabel(ref({ doi: '10.1000/xyz' })), 'doi:10.1000/xyz')
})

test('references: a row carrying nothing at all returns null, for the caller to say so', () => {
  assert.equal(referenceLabel(ref()), null)
  assert.equal(referenceLabel(ref({ title: '', raw_text: '  ', doi: '' })), null)
})


// --- ADR-018 graph vocabulary (ROADMAP 23) ---------------------------------------------------
//
// The polarity is the whole decision: opt-in is what keeps the families feature from re-flooding
// the graph as it grows, so an untouched family must never be counted in.

test('graph vocabulary is the opted-in subset, never the whole list', () => {
  const fams = [
    family('BM25', [], 3, true),
    family('llm family', ['llm'], 5),
    family('cre', [], 0, true),
  ]
  assert.deepEqual(
    graphVocabulary(fams).map((f) => f.canonical),
    ['BM25', 'cre'],
  )
})

test('an untouched library has an empty graph vocabulary', () => {
  assert.deepEqual(graphVocabulary([family('a', []), family('b', ['x'], 2)]), [])
})

test('a concept with no members and no documents is still listed as a concept', () => {
  // Most opted-in concepts have no members and no documents — the shape the unused split hides.
  // The split is applied to the terms alone, so a chosen concept can never be hidden by it.
  const bare = family('cre', [], 0, true)
  assert.deepEqual(splitInheritedFamilies([bare]).inherited, [bare], 'fixture: this row IS bare')
  assert.deepEqual(graphVocabulary([bare]), [bare])
  assert.deepEqual(splitInheritedFamilies(termFamilies([bare])), { real: [], inherited: [] })
})

// ---- concepts and terms; exact and broad forms (ADR-054) -----------------------------------

test('a row is a concept once it is on the graph, and a term otherwise', () => {
  const fams = [family('BM25', [], 3, true), family('pose', [], 17), family('cohan', [], 2)]
  assert.deepEqual(
    graphVocabulary(fams).map((f) => f.canonical),
    ['BM25'],
  )
  assert.deepEqual(
    termFamilies(fams).map((f) => f.canonical),
    ['pose', 'cohan'],
  )
  // The two lists partition the vocabulary: nothing is in both, nothing is in neither.
  assert.equal(graphVocabulary(fams).length + termFamilies(fams).length, fams.length)
})

test('a member is exact, broad, or not yet classified', () => {
  const kd: KeywordFamily = {
    ...family('knowledge distillation', ['distillation', 'kd', 'KD loss'], 2, true),
    broad: ['distillation'],
    exact: ['kd'],
  }
  assert.equal(memberBreadth(kd, 'distillation'), 'broad')
  assert.equal(memberBreadth(kd, 'kd'), 'exact')
  // Unclassified is its own state: the server counts it as exact, but nobody decided that.
  assert.equal(memberBreadth(kd, 'KD loss'), null)
})

test('clicking a set mark clears it; clicking the other one sets it', () => {
  assert.equal(nextBreadth(null, 'broad'), 'broad')
  assert.equal(nextBreadth('broad', 'broad'), null)
  assert.equal(nextBreadth('broad', 'exact'), 'exact')
  assert.equal(nextBreadth('exact', 'exact'), null)
})

test('a form shows the mark being saved until the server has answered', () => {
  const cl: KeywordFamily = {
    ...family('contrastive learning', ['contrastive'], 1, true),
    broad: [],
    exact: [],
  }
  assert.equal(shownBreadth({}, cl, 'contrastive'), null)
  // The click has gone out and the stored mark is still unset: the control shows broad at once.
  const saving = { [markKey(cl.id, 'contrastive')]: 'broad' as const }
  assert.equal(shownBreadth(saving, cl, 'contrastive'), 'broad')
  // Clearing is a save too, and `null` is its value — present in the map, not absent from it.
  const marked: KeywordFamily = { ...cl, broad: ['contrastive'] }
  assert.equal(shownBreadth({ [markKey(cl.id, 'contrastive')]: null }, marked, 'contrastive'), null)
  // Another form's save does not touch this one.
  assert.equal(shownBreadth({ [markKey(cl.id, 'other')]: 'exact' }, marked, 'contrastive'), 'broad')
  // When the save ends its key is dropped, and the stored mark shows again.
  const done = withoutKey({ [markKey(cl.id, 'contrastive')]: null }, markKey(cl.id, 'contrastive'))
  assert.deepEqual(done, {})
  assert.equal(shownBreadth(done, marked, 'contrastive'), 'broad')
})

test('a row adds any typed form, except a blank, its own name, or one it has', () => {
  const dr: KeywordFamily = family('dense retrieval', ['dense retriever'], 1, true)
  // Not an extracted keyword of any document, and still a form the library may write.
  assert.equal(formToAdd(dr, '  DPR '), 'DPR')
  assert.equal(formToAdd(dr, ''), null)
  assert.equal(formToAdd(dr, '   '), null)
  assert.equal(formToAdd(dr, undefined), null)
  assert.equal(formToAdd(dr, 'Dense Retrieval'), null)
  assert.equal(formToAdd(dr, 'DENSE RETRIEVER'), null)
})

const deletion = (over: Partial<KeywordFamilyDeletion>): KeywordFamilyDeletion => ({
  id: 'x',
  canonical: 'dbs',
  is_concept: true,
  aliases: 0,
  has_definition: false,
  definition_candidates: 0,
  placements: 0,
  triage: 0,
  presence_documents: 0,
  ...over,
})

test('a deletion names what goes with the row, and only what is there', () => {
  assert.deepEqual(
    deletionLosses(
      deletion({
        aliases: 2,
        has_definition: true,
        definition_candidates: 4,
        placements: 1,
        triage: 1,
        presence_documents: 5,
      }),
    ),
    [
      '2 forms',
      'its chosen definition',
      '3 other definition options',
      '1 place in the field tree',
      '1 gap decision',
      'its place on the graph (5 documents)',
    ],
  )
  // Candidates with nothing chosen are all "other" options; one form and one document are singular.
  assert.deepEqual(
    deletionLosses(deletion({ aliases: 1, definition_candidates: 1, presence_documents: 1 })),
    ['1 form', '1 other definition option', 'its place on the graph (1 document)'],
  )
})

test('a term with nothing attached loses nothing', () => {
  assert.deepEqual(deletionLosses(deletion({ is_concept: false })), [])
})

// --- a collection opened from the Summary layout (ROADMAP 112) -------------------------------- //

test('an issue collection shows exactly the ids it was opened with, and names itself', () => {
  const issue = { kind: 'issue', value: 'missing_year', folder: null, ids: ['b', 'd'] } as const
  const shown = docsFor(DOCS, { ...issue, ids: [...issue.ids] }, new Date())
  assert.deepEqual(
    shown.map((d) => d.id),
    ['b', 'd'],
  )
  assert.equal(collectionLabel({ ...issue, ids: [] }), 'No year')
  const names = new Map([['f1', 'Thesis']])
  assert.equal(
    collectionLabel({ kind: 'issue', value: 'no_text', folder: 'f1', ids: [] }, names),
    'Gave no text in Thesis',
  )
})

test('two issue collections are the same only in the same scope', () => {
  const lib = { kind: 'issue', value: 'missing_year', folder: null, ids: [] } as const
  const inFolder = { kind: 'issue', value: 'missing_year', folder: 'f1', ids: [] } as const
  assert.equal(sameCollection({ ...lib, ids: [] }, { ...lib, ids: ['x'] }), true)
  assert.equal(sameCollection({ ...lib, ids: [] }, { ...inFolder, ids: [] }), false)
  assert.equal(sameCollection({ kind: 'folder', value: 'f1' }, { kind: 'folder', value: 'f1' }), true)
})

test('metaLine puts one spaced dot between the parts it has, and none around a missing one', () => {
  assert.equal(metaLine(['pdf', '2017', '15 pages']), 'pdf · 2017 · 15 pages')
  assert.equal(metaLine(['pdf', null, '15 pages', undefined, false, '']), 'pdf · 15 pages')
  assert.equal(metaLine(['pdf']), 'pdf')
  assert.equal(metaLine([]), '')
})

test('a tile names the file type only when it is not PDF (interface review item 12)', () => {
  assert.equal(tileFormat({ format: 'pdf' }), '')
  assert.equal(tileFormat({ format: 'PDF' }), '')
  assert.equal(tileFormat({ format: 'epub' }), 'epub')
})
