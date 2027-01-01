// Client-side library navigation model (feature-library-redesign.md, L4 Phase A).
// Collections are computed from the LibraryDocument payload the API already ships
// (Decision 5: Phase A filters client-side) — no backend involvement; Phase B wires
// server-side folders + the folder-tree endpoint.
import type {
  DocKind,
  KeywordFamily,
  KeywordFamilyDeletion,
  LibraryDocument,
  LibraryFolder,
  MemberBreadth,
} from '../core/types'
import type { SummaryIssue } from '../core/types/summary'

export type DateBucket = 'today' | 'week' | 'month' | 'earlier'

// The active collection shown in the main-pane grid.
// 'folder' carries a folder **id**, not a name (ADR-025 F1, spec D2): root folder names are not
// unique (the DB constraint is (name, parent_folder_id) and SQLite treats NULL parents as
// distinct), so a name cannot key a filter.
// Keywords are NOT a collection kind — they are a multi-select facet (see keywordFacets below),
// orthogonal to the single-select structural nav. Type/Date/Folder stay mutually exclusive.
export type LibraryCollection =
  | { kind: 'all' }
  | { kind: 'type'; value: string }
  | { kind: 'date'; value: DateBucket }
  | { kind: 'folder'; value: string }
  // Opened from the Summary layout's *Show the N* (ROADMAP 112): the documents one count names,
  // in the library or one folder. `ids` is what the server's `issue` filter returned when it was
  // opened, so the grid shows exactly the N the count said; it is not re-read until reopened.
  | { kind: 'issue'; value: SummaryIssue; folder: string | null; ids: string[] }
  // *Needs a look* (ROADMAP 127), in the library or one folder: its own list, not tiles.
  | { kind: 'looks'; folder: string | null }
  // *Metadata to check*, in the library or one folder: a list of its own too.
  | { kind: 'metadata'; folder: string | null }

/** The crumb's label for a collection opened from the summary. */
export const ISSUE_LABELS: Record<SummaryIssue, string> = {
  no_text: 'Gave no text',
  flagged: 'Flagged at indexing',
  missing_title: 'No title',
  title_is_boilerplate: 'Title is page text',
  title_not_on_first_page: 'Title not on its first page',
  missing_authors: 'No authors',
  missing_year: 'No year',
  year_before_references: 'Year earlier than its references',
  year_disagrees: 'Year differs from what it prints',
  authors_disagree: 'Authors differ from its own citation',
  missing_doi: 'No DOI',
  doi_disagrees: 'DOI differs from what it prints',
  no_references: 'No references on record',
  no_figures: 'No figures on record',
  no_keywords: 'No keywords',
  letter_spaced: 'Letter-spaced text',
  addressed_to_ai: 'Text addressed to an AI',
  text_not_checked: 'Not checked for text addressed to an AI',
  figures_descriptions_dropped: 'Figure descriptions dropped',
  references_fewer_than_before: 'Fewer references than before a re-run',
  references_heading_only: 'A references heading, but no entries',
  references_none: 'No reference list found',
  references_few: 'Only a few references found',
  references_short_of_cited: 'Cite more references than were found',
  references_not_looked_for: 'References not looked for yet',
  figures_uncaptioned: 'Figures without a caption',
  tables_missed: "Tables that weren't extracted",
  tables_uncertain: 'Tables left out as uncertain',
}

// The labels have to say what the bucket *is*, because the buckets are relative and adjacent:
// "Earlier" sat next to "This month" and read as a calendar term — this year? last year? — when it
// actually means "added more than a month ago". Naming the boundary is the only way a reader can
// tell which of two neighbouring buckets a document will be in.
export const DATE_BUCKET_LABELS: Record<DateBucket, string> = {
  today: 'Today',
  week: 'This week',
  month: 'This month',
  earlier: 'Over a month ago',
}
const DATE_BUCKET_ORDER: DateBucket[] = ['today', 'week', 'month', 'earlier']

// Bucket an ISO added_at relative to now (Decision 3b). An unknown date buckets nowhere —
// the doc stays reachable via All documents; claiming "Over a month ago" for an unknown date would
// break L1's honest-empty rule.
export function dateBucket(addedAt: string | null, now: Date): DateBucket | null {
  if (!addedAt) return null
  const t = new Date(addedAt).getTime()
  if (Number.isNaN(t)) return null
  const dayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const day = 86_400_000
  if (t >= dayStart) return 'today'
  if (t >= dayStart - 6 * day) return 'week'
  if (t >= dayStart - 29 * day) return 'month'
  return 'earlier'
}

export function docsFor(
  documents: LibraryDocument[],
  c: LibraryCollection,
  now: Date,
): LibraryDocument[] {
  switch (c.kind) {
    case 'all':
      return documents
    case 'type':
      return documents.filter((d) => d.format === c.value)
    case 'date':
      return documents.filter((d) => dateBucket(d.added_at, now) === c.value)
    case 'folder':
      return documents.filter((d) => d.folder_ids.includes(c.value))
    case 'looks':
    case 'metadata':
      return c.folder === null ? documents : documents.filter((d) => d.folder_ids.includes(c.folder as string))
    case 'issue': {
      const ids = new Set(c.ids)
      return documents.filter((d) => ids.has(d.id))
    }
  }
}

// `folderNames` resolves a folder id → its display name. A folder deleted in another view falls
// back to a neutral label rather than showing a raw uuid.
export function collectionLabel(c: LibraryCollection, folderNames?: Map<string, string>): string {
  switch (c.kind) {
    case 'all':
      return 'All documents'
    case 'type':
      return c.value.toUpperCase()
    case 'date':
      return DATE_BUCKET_LABELS[c.value]
    case 'folder':
      return folderNames?.get(c.value) ?? 'Folder'
    case 'looks':
      return c.folder === null ? 'Needs a look' : `Needs a look in ${folderNames?.get(c.folder) ?? 'a folder'}`
    case 'metadata':
      return c.folder === null ? 'Metadata to check' : `Metadata to check in ${folderNames?.get(c.folder) ?? 'a folder'}`
    case 'issue': {
      const label = ISSUE_LABELS[c.value]
      if (c.folder === null) return label
      return `${label} in ${folderNames?.get(c.folder) ?? 'a folder'}`
    }
  }
}

export function sameCollection(a: LibraryCollection, b: LibraryCollection): boolean {
  return (
    a.kind === b.kind &&
    (a as { value?: string }).value === (b as { value?: string }).value &&
    (a as { folder?: string | null }).folder === (b as { folder?: string | null }).folder
  )
}

// Row label: prefer "Title — First Author" over the raw filename (which stays the tooltip).
// Moved here from Sidebar.svelte — the breadcrumb and search use the combined label.
export function docLabel(d: LibraryDocument): string {
  if (!d.title) return d.filename
  if (!d.authors) return d.title
  const first = authorLabel(d)
  return first ? `${d.title} · ${first}` : d.title
}

/** The folder that has this name already, as the engine compares names: spaces around it and capitals
 *  do not count, and making it again gives that one back. */
export function folderNamed(folders: readonly LibraryFolder[], name: string): LibraryFolder | null {
  const key = name.trim().toLowerCase()
  return key === '' ? null : (folders.find((f) => f.name.trim().toLowerCase() === key) ?? null)
}

// Just the author part, or '' when unknown. Up to three authors show in full (books, small
// collaborations); four or more collapse to "First Author et al." The tile renders this on its
// own byline (the breadcrumb/search still use docLabel). Space-only author strings that don't
// split cleanly stay as one name and are ellipsis-truncated by the tile CSS (user can fix in
// the edit modal). Splits on ; , & and the word "and".
export function authorLabel(d: Pick<LibraryDocument, 'authors'>): string {
  if (!d.authors) return ''
  const names = d.authors
    .split(/\s*(?:;|,|&|\band\b)\s*/)
    .map((n) => n.trim())
    .filter(Boolean)
  if (names.length === 0) return ''
  if (names.length <= 3) return names.join(', ')
  return `${names[0]} et al.`
}

/** The file type a tile names, or '' for PDF: nearly every document is one, so it says nothing. */
export function tileFormat(d: Pick<LibraryDocument, 'format'>): string {
  return d.format.toLowerCase() === 'pdf' ? '' : d.format
}

/** The kinds a person can choose, with the word each is shown as (ADR-079). */
export const KIND_NAMES: Record<DocKind, string> = {
  paper: 'Paper',
  book: 'Book',
  thesis: 'Thesis',
  report: 'Report',
  other: 'Other',
}

/** Past this many pages a document nobody gave a kind gets the book's icon. Its length is all the app
 *  knows then: a thesis or a long report gets it too, so it stays a sign and is never put in words. */
export const BOOK_PAGES = 100

export function bookLength(d: Pick<LibraryDocument, 'format' | 'page_count'>): boolean {
  return d.format.toLowerCase() === 'epub' || (d.page_count ?? 0) > BOOK_PAGES
}

/** The icon beside a title. A report and *other* keep the page: at 14 px a sign of their own looks
 *  like it, and the hover text has the word. */
export function kindSign(d: Pick<LibraryDocument, 'kind' | 'format' | 'page_count'>): 'book' | 'graduation-cap' | 'file-text' {
  if (d.kind === 'thesis') return 'graduation-cap'
  if (d.kind === 'book' || (d.kind === null && bookLength(d))) return 'book'
  return 'file-text'
}

export interface KindLine {
  value: string
  /** Nobody said it: `value` gives the reason for the sign. */
  none: boolean
  yours: boolean
  from: string | null
}

/** The *Kind* line of a paper's *Metadata* block, or null: a short document nobody gave a kind has
 *  none, as it would stand on nearly every paper. A guess is a sign and its reason, never a kind. */
export function kindLine(d: Pick<LibraryDocument, 'kind' | 'format' | 'page_count' | 'edited_fields'>): KindLine | null {
  if (d.kind !== null) {
    const yours = d.edited_fields.includes('kind')
    return { value: KIND_NAMES[d.kind], none: false, yours, from: yours ? null : 'from Zotero' }
  }
  if (!bookLength(d)) return null
  const why = d.format.toLowerCase() === 'epub' ? 'it is an EPUB' : `it has ${d.page_count?.toLocaleString('en-US')} pages`
  return { value: `Not set. It has the book sign because ${why}`, none: true, yours: false, from: null }
}

/** What a row's hover text adds to the title: the kind when somebody said it, the pages, and the file
 *  type when it is not a PDF. */
export function rowFacts(d: Pick<LibraryDocument, 'kind' | 'format' | 'page_count'>): string {
  const pages = d.page_count ? `${d.page_count.toLocaleString('en-US')} ${d.page_count === 1 ? 'page' : 'pages'}` : ''
  const type = d.format.toLowerCase() === 'pdf' ? '' : d.format.toUpperCase()
  return [d.kind && KIND_NAMES[d.kind], pages, type].filter(Boolean).join(', ')
}

// Library sort order — a client-side sort over the already-filtered collection. Directions match
// the useful default per key (dates newest-first, names A→Z).
export type LibrarySort = 'title-az' | 'author-az' | 'pub-desc' | 'added-desc'

export function sortDocs(docs: LibraryDocument[], sort: LibrarySort): LibraryDocument[] {
  const copy = [...docs]
  const title = (d: LibraryDocument) => (d.title ?? d.filename).toLowerCase()
  // No-author docs sort last under Author A→Z (￿ is above any real letter).
  const author = (d: LibraryDocument) => (authorLabel(d) || '￿').toLowerCase()
  switch (sort) {
    case 'title-az':
      return copy.sort((a, b) => title(a).localeCompare(title(b)))
    case 'author-az':
      return copy.sort((a, b) => author(a).localeCompare(author(b)) || title(a).localeCompare(title(b)))
    case 'pub-desc':
      return copy.sort((a, b) => (b.year ?? -Infinity) - (a.year ?? -Infinity))
    case 'added-desc':
      return copy.sort((a, b) => (b.added_at ?? '').localeCompare(a.added_at ?? ''))
  }
}

// Search filter (Decision 5a): the title, the file name, the authors, and the words a person put on
// the paper (ADR-078). Not the app's words: many are wrong, and the filter lists them.
export function filterDocs(documents: LibraryDocument[], query: string): LibraryDocument[] {
  const q = query.trim().toLowerCase()
  if (q === '') return documents
  return documents.filter(
    (d) =>
      docLabel(d).toLowerCase().includes(q) ||
      d.filename.toLowerCase().includes(q) ||
      (d.authors ?? '').toLowerCase().includes(q) ||
      d.own_keywords.some((k) => k.toLowerCase().includes(q)),
  )
}

export interface Group<T extends string = string> {
  value: T
  count: number
}

export function typeGroups(documents: LibraryDocument[]): Group[] {
  const m = new Map<string, number>()
  for (const d of documents) m.set(d.format, (m.get(d.format) ?? 0) + 1)
  return [...m.entries()]
    .map(([value, count]) => ({ value, count }))
    .sort((a, b) => b.count - a.count || a.value.localeCompare(b.value))
}

export function dateGroups(documents: LibraryDocument[], now: Date): Group<DateBucket>[] {
  const m = new Map<DateBucket, number>()
  for (const d of documents) {
    const b = dateBucket(d.added_at, now)
    if (b) m.set(b, (m.get(b) ?? 0) + 1)
  }
  return DATE_BUCKET_ORDER.filter((b) => m.has(b)).map((b) => ({
    value: b,
    count: m.get(b) ?? 0,
  }))
}

// NOTE: there is deliberately no `folderGroups(documents)` (retired in ADR-025 F1, spec D3).
// A folder derived from the document payload cannot exist while empty — and an empty folder you
// cannot see is a folder you cannot add documents to. The rail renders GET /api/library/folders
// instead, which carries every folder plus its own doc_count.
export function folderNameMap(folders: LibraryFolder[]): Map<string, string> {
  return new Map(folders.map((f) => [f.id, f.name]))
}

// ---------------------------------------------------------------------------
// Keyword facets — multi-select filtering over the keyword chips (AND semantics).
// ---------------------------------------------------------------------------

export interface KeywordFacet {
  value: string
  count: number // docs in the current (faceted) result set that carry this keyword
  selected: boolean
  available: boolean // adding this keyword still leaves a result (always true when selected)
}

// `keywordsOf` extracts a document's facet units. Defaults to its raw keywords; a caller passes
// `familyUnitsOf(...)` (below) to filter/count over family-collapsed units instead. The default
// makes the no-families path byte-identical to the pre-PR-1 behavior.
type KeywordsOf = (d: LibraryDocument) => string[]
const rawKeywordsOf: KeywordsOf = (d) => d.keywords

// AND semantics: a document must carry *every* selected keyword. Empty selection = no filter.
// This is the narrowing that makes "grey out unavailable" meaningful — under OR, adding a
// keyword only ever broadens, so nothing is ever unavailable.
export function facetFilter(
  documents: LibraryDocument[],
  selected: string[],
  keywordsOf: KeywordsOf = rawKeywordsOf,
): LibraryDocument[] {
  if (selected.length === 0) return documents
  return documents.filter((d) => {
    const units = new Set(keywordsOf(d))
    return selected.every((k) => units.has(k))
  })
}

// Facet chips for the current pool. `base` is the collection+search result *before* keyword
// facets; `selected` the active keywords. Each chip's `count` is how many of the current
// (faceted) results also carry it — i.e. what the grid would narrow to if you added it — so a
// chip greys out (`available: false`) exactly when adding it would empty the grid. Selected chips
// always appear (pinned first) and stay `available` so they can be removed even when the
// selection is over-constrained. Pure + deterministic (ties break alphabetically), so it is
// unit-testable and stable across renders.
export function keywordFacets(
  base: LibraryDocument[],
  selected: string[],
  keywordsOf: KeywordsOf = rawKeywordsOf,
): KeywordFacet[] {
  const sel = new Set(selected)
  const faceted = facetFilter(base, selected, keywordsOf)
  const counts = new Map<string, number>()
  for (const d of faceted)
    for (const k of new Set(keywordsOf(d))) counts.set(k, (counts.get(k) ?? 0) + 1)
  // Universe = every unit in the pre-facet pool, plus the selected ones (which may no longer
  // appear in `base` after a collection switch but must still render as removable chips).
  const universe = new Set<string>(selected)
  for (const d of base) for (const k of keywordsOf(d)) universe.add(k)

  const facets: KeywordFacet[] = [...universe].map((value) => {
    const isSelected = sel.has(value)
    const count = counts.get(value) ?? 0
    return { value, count, selected: isSelected, available: isSelected || count > 0 }
  })
  facets.sort((a, b) => {
    if (a.selected !== b.selected) return a.selected ? -1 : 1
    if (a.available !== b.available) return a.available ? -1 : 1
    return b.count - a.count || a.value.localeCompare(b.value)
  })
  return facets
}

// ---------------------------------------------------------------------------
// Tag families (feature-tag-families.md, PR-1) — synonym-collapse over keyword facets.
// A family is a curated Concept whose alias keywords collapse into one facet unit
// (ADR-015). This is a pre-facet grouping step: `facetFilter`/`keywordFacets` above stay
// unchanged and operate on whatever `keywordsOf` hands them.
// ---------------------------------------------------------------------------

// Case-insensitive keyword-name -> canonical-label map (a family's own canonical maps to
// itself too, so re-mapping an already-canonical value is a no-op). Un-familied keywords are
// absent — callers fall back to the raw keyword name.
export function familyCanonicalMap(families: KeywordFamily[]): Map<string, string> {
  const m = new Map<string, string>()
  for (const f of families) {
    m.set(f.canonical.toLowerCase(), f.canonical)
    for (const alias of f.aliases) m.set(alias.toLowerCase(), f.canonical)
  }
  return m
}

// Canonical label -> its family, for "N forms" display (the overlay looks up a facet's value
// here to show its member keywords). Absent = an un-familied, single-keyword facet.
export function familyByCanonical(families: KeywordFamily[]): Map<string, KeywordFamily> {
  return new Map(families.map((f) => [f.canonical, f]))
}

// A `keywordsOf` accessor that collapses each doc's keywords through `canonicalOf` (deduping),
// for use with `facetFilter`/`keywordFacets`. When `canonicalOf` is empty (no families exist)
// this is behaviorally identical to the raw keyword list.
export function familyUnitsOf(canonicalOf: Map<string, string>): KeywordsOf {
  return (d) => {
    const units = new Set<string>()
    for (const k of d.keywords) units.add(canonicalOf.get(k.toLowerCase()) ?? k)
    return [...units]
  }
}

// Re-point a live keyword selection after a family write (PR-2.5 D5). The Manage view is opened
// *from* the facet overlay — i.e. exactly where a selection is live — so grouping `llm` into a
// family left the grid filtering on a unit that no longer exists: empty results behind a chip that
// still looked selectable (`keywordFacets`' universe includes `selected` by design, so it renders).
//
// Two moves, one for each direction of a family write: map each selection through the *new*
// canonical map (create/rename/add-member), then drop anything that is no longer a unit of any
// document (delete/remove-member). `documents` must be the whole library, not the active
// collection — a selection that is merely out-of-collection must stay, so it can still be removed.
export function remapSelection(
  selected: string[],
  canonicalOf: Map<string, string>,
  documents: LibraryDocument[],
): string[] {
  if (selected.length === 0) return selected
  const unitsOf = familyUnitsOf(canonicalOf)
  const live = new Set<string>()
  for (const d of documents) for (const u of unitsOf(d)) live.add(u)
  const remapped = selected.map((k) => canonicalOf.get(k.toLowerCase()) ?? k)
  return [...new Set(remapped)].filter((k) => live.has(k))
}

// Float the selected units to the front of a tile's chip row (PR-2.6). The reason a document is
// in the grid must be visible even when its chips would otherwise fall past the `+N` cap — so this
// is ordering, not filtering: nothing is dropped, and an empty or non-matching selection returns
// the input untouched (that is what keeps the no-families path byte-identical).
//
// It takes *units*, not raw keywords, which is the whole of defect D6: the grid matched
// `activeKeywords.includes(rawKeyword)`, but a family selection holds the **canonical**
// (`Large language model`) while tiles held the raw forms (`llm`/`llms`), so the match could never
// fire — measured live at 0 of 25 chips highlighted against 19 for a plain keyword.
export function orderedUnits(units: string[], active: string[]): string[] {
  if (active.length === 0) return units
  const selected = new Set(active)
  const hit = units.filter((u) => selected.has(u))
  if (hit.length === 0) return units
  return [...hit, ...units.filter((u) => !selected.has(u))]
}

// --- PR-2.7: the rare tail, and inherited vocabulary ------------------------------------------ //

// A facet exists to *partition* a set. A keyword on one document partitions nothing — selecting it
// yields that document, which search already does better — so the 1-doc tail has near-zero
// filtering value whether it is junk or gold. That is why the threshold is a principled default
// rather than a quality judgement: on the real corpus it demotes exactly the strings nobody wants
// to scroll past (`mathrm`, `102ff`, `fne-tune`) *and* the real specialist vocabulary
// (`va1v`, `avpv`) without having to tell them apart. Nothing is destroyed: the tail is one toggle
// (or one search) away. Presentation only — not a retrieval setting, so no eval gate.
export const RARE_MAX_DOCS = 1

// How many documents carry each unit, over a fixed pool. Deliberately independent of the current
// selection, so the rare set does not shift under the user as they filter (`KeywordFacet.count` is
// relative to the faceted pool and would).
export function unitDocCounts(
  documents: LibraryDocument[],
  keywordsOf: KeywordsOf = rawKeywordsOf,
): Map<string, number> {
  const counts = new Map<string, number>()
  for (const d of documents)
    for (const unit of new Set(keywordsOf(d))) counts.set(unit, (counts.get(unit) ?? 0) + 1)
  return counts
}

// Split facets into the ones worth showing and the demoted tail. A **selected** facet is never
// demoted — hiding a chip the user still has to be able to unselect is the one thing this must not
// do (same rule the overlay's search box already follows).
export function splitRareFacets(
  facets: KeywordFacet[],
  docCounts: Map<string, number>,
  maxDocs: number = RARE_MAX_DOCS,
): { common: KeywordFacet[]; rare: KeywordFacet[] } {
  const common: KeywordFacet[] = []
  const rare: KeywordFacet[] = []
  for (const f of facets) {
    const rareEnough = !f.selected && (docCounts.get(f.value) ?? 0) <= maxDocs
    ;(rareEnough ? rare : common).push(f)
  }
  // Honest-empty: never render an empty list while hiding content. In a small collection every
  // keyword can be a 1-doc keyword, and collapsing all of them would look broken rather than
  // informative — so when nothing survives, nothing is demoted either.
  return common.length === 0 ? { common: facets, rare: [] } : { common, rare }
}

// *Filter by keyword* with a person's own words on top, however few papers have them (ADR-078).
// Without any it is `splitRareFacets`. With some the list is never empty, so the app's words on one
// paper are always the folded ones.
export function splitOwnFacets(
  facets: KeywordFacet[],
  own: ReadonlySet<string>,
  docCounts: Map<string, number>,
): { own: KeywordFacet[]; common: KeywordFacet[]; rare: KeywordFacet[] } {
  const mine = facets.filter((f) => own.has(f.value))
  if (mine.length === 0) return { own: [], ...splitRareFacets(facets, docCounts) }
  const common: KeywordFacet[] = []
  const rare: KeywordFacet[] = []
  for (const f of facets) {
    if (own.has(f.value)) continue
    const rareEnough = !f.selected && (docCounts.get(f.value) ?? 0) <= RARE_MAX_DOCS
    ;(rareEnough ? rare : common).push(f)
  }
  return { own: mine, common, rare }
}

// Split a list of rows into those that filter something today and those that do not: a row with
// no member keywords and no documents. The Manage-keywords view applies this to the terms
// (ADR-054) and shows the second group as "unused", hidden by default and never deleted — the
// search and a toggle both reach it. On the reference library that is 103 of 344 terms, keywords
// that no document carries any more.
//
// The name dates from when the group was the vocabulary seeded for the concept graph; concepts
// are now listed on their own and are never hidden (ADR-054).
export function splitInheritedFamilies(families: KeywordFamily[]): {
  real: KeywordFamily[]
  inherited: KeywordFamily[]
} {
  const real: KeywordFamily[] = []
  const inherited: KeywordFamily[] = []
  for (const f of families) (f.aliases.length === 0 && f.doc_count === 0 ? inherited : real).push(f)
  return { real, inherited }
}

// Graph vocabulary (ADR-018). A family's concept is on the concept graph only when it opts in,
// and on a real library the opted-in set is a small minority of the rows — 13 of 357 here. Pure
// and separate from the component for the usual reason — `.ts` is testable under node:test,
// `.svelte` is not.
export function graphVocabulary(families: KeywordFamily[]): KeywordFamily[] {
  return families.filter((f) => f.graph_include)
}

/** What a row of *Manage keywords* says about its documents, and the hover text that explains it.
 *
 *  Two counts exist: the documents whose **keywords** carry a form (what the Library's filter finds)
 *  and, for a concept, the documents whose **text** names it (what the Graph shows). A concept leads
 *  with the Graph's: "keyword in 0 docs" beside a concept the Graph finds in 19 read as a fault, even
 *  with its label (the walk, 2026-12-22). `graphDocs` is documents per concept in the last built
 *  graph, null when there is none; that graph holds every concept taken on when it was built, so one
 *  it lacks was taken on since. */
export function familyCount(
  f: KeywordFamily,
  graphDocs: ReadonlyMap<string, number> | null,
): { text: string; hint: string } {
  const docs = (n: number): string => `${n.toLocaleString('en-US')} ${n === 1 ? 'doc' : 'docs'}`
  const carry = f.doc_count === 1 ? 'carries' : 'carry'
  const asKeyword = `${docs(f.doc_count)} ${carry} it as a keyword, which is what the Library’s filter finds.`
  if (!f.graph_include || graphDocs === null)
    return {
      text: `keyword in ${docs(f.doc_count)}`,
      hint: 'Documents whose keywords carry this name or one of its forms, as the Library’s filter counts them.',
    }
  const found = graphDocs.get(f.id)
  if (found === undefined)
    return { text: 'not in the graph yet', hint: `The Graph counts it at its next Rebuild. ${asKeyword}` }
  return {
    text: `in ${docs(found)}`,
    hint: `Documents whose text names it, counted when the Graph was last built. ${asKeyword}`,
  }
}

// Concepts and terms (ADR-054). A row is a *concept* once the user has taken it on — the same
// flag as the graph vocabulary above — and every other row is a *term*: a word the library uses.
// The Manage-keywords view lists the two apart, because only a concept's forms count as presence.
// (The two lists replaced an "on the graph" lens over one list: a lens could be off, and then the
// 13 chosen rows sat among 344 others.)
export function termFamilies(families: KeywordFamily[]): KeywordFamily[] {
  return families.filter((f) => !f.graph_include)
}

/** How one member of a family counts (ADR-054): `exact` always means the concept, `broad` also
 *  matches other things and is counted beside presence, `null` is unclassified — which the server
 *  reads as exact, so it is shown as neither rather than as a decision somebody took. */
export function memberBreadth(family: KeywordFamily, alias: string): MemberBreadth {
  if (family.broad.includes(alias)) return 'broad'
  if (family.exact.includes(alias)) return 'exact'
  return null
}

/** Clicking a mark that is already set clears it; clicking the other one sets it. */
export function nextBreadth(current: MemberBreadth, clicked: 'exact' | 'broad'): MemberBreadth {
  return current === clicked ? null : clicked
}

/** The mark a form's control shows: the one being saved while a save is in flight, else the stored
 *  one. A mark is set by toggling, so a control that kept showing the stored mark until the server
 *  answered invited a second click — and the second click cleared what the first had set. `saving`
 *  maps `markKey` to the mark on its way; a key that is absent is not being saved. */
export function shownBreadth(
  saving: Readonly<Record<string, MemberBreadth>>,
  family: KeywordFamily,
  alias: string,
): MemberBreadth {
  const key = markKey(family.id, alias)
  return key in saving ? saving[key] : memberBreadth(family, alias)
}

/** One form of one family, as a key for per-form state in the view. */
export function markKey(familyId: string, alias: string): string {
  return `${familyId}|${alias}`
}

/** `record` without `key`, as a new object — the view's per-form state is replaced, never mutated. */
export function withoutKey<T>(record: Readonly<Record<string, T>>, key: string): Record<string, T> {
  return Object.fromEntries(Object.entries(record).filter(([k]) => k !== key))
}

/** What typing into a row's "add a form" field would add, or `null` when it would add nothing.
 *
 *  The field takes any text, not only an extracted keyword: a form is a string the library may
 *  write (`DPR`, `contrastive`), and most are not keywords of any document. Blank text adds
 *  nothing, and neither does the family's own name or a form it already has — compared without
 *  case, as the server compares them. */
export function formToAdd(family: KeywordFamily, typed: string | undefined): string | null {
  const form = (typed ?? '').trim()
  if (form === '') return null
  const lowered = form.toLowerCase()
  if (family.canonical.toLowerCase() === lowered) return null
  if (family.aliases.some((a) => a.toLowerCase() === lowered)) return null
  return form
}

/** What deleting a family removes, as the lines its confirmation shows (ADR-054).
 *
 * Only what is there is named — a term with nothing attached gets an empty list, and the caller
 * says so. The last entry is how much of the graph rests on the row, which is derived and comes
 * back on a rebuild; everything before it is curated and does not. */
export function deletionLosses(d: KeywordFamilyDeletion): string[] {
  const plural = (n: number, one: string, many: string): string => `${n} ${n === 1 ? one : many}`
  const out: string[] = []
  if (d.aliases > 0) out.push(plural(d.aliases, 'form', 'forms'))
  if (d.has_definition) out.push('its chosen definition')
  const others = d.definition_candidates - (d.has_definition ? 1 : 0)
  if (others > 0) out.push(plural(others, 'other definition option', 'other definition options'))
  if (d.placements > 0) out.push(plural(d.placements, 'place in the field tree', 'places in the field tree'))
  if (d.triage > 0) out.push(plural(d.triage, 'gap decision', 'gap decisions'))
  if (d.presence_documents > 0)
    out.push(`its place on the graph (${plural(d.presence_documents, 'document', 'documents')})`)
  return out
}

// The one line that stands for a collapsed parent block in the Chunks list.
//
// A list of "Block 0 / Block 1 / Block 2" is not navigable — the reader collapsed the blocks to
// scan them, so each row has to say what is in it. The text is stored markdown, so the leading
// decoration (`## `, `**`, `> `, list bullets) is stripped: it carries no meaning at one line
// wide and pushes the words that do out of view. Truncation is at a word boundary, because a
// preview cut mid-word reads as corruption.
export function blockPreview(text: string | null, max: number = 90): string {
  const flat = (text ?? '')
    .replace(/\s+/g, ' ')
    .replace(/^[#>\s]*/, '')
    .replace(/[*_`]+/g, '')
    .trim()
  if (flat.length <= max) return flat
  const cut = flat.slice(0, max)
  const lastSpace = cut.lastIndexOf(' ')
  return `${(lastSpace > max * 0.6 ? cut.slice(0, lastSpace) : cut).trimEnd()}…`
}

// Case-insensitive substring filter used by the pickers that got too long to scan (PR-2.7 F3).
export function filterByQuery<T>(items: T[], query: string, textOf: (item: T) => string): T[] {
  const q = query.trim().toLowerCase()
  if (q === '') return items
  return items.filter((i) => textOf(i).toLowerCase().includes(q))
}

/**
 * A line of facts about a document, `pdf · 2017 · 15 pages`: the present parts, one ` · ` between
 * each. Built here rather than in markup because Svelte 5 drops the space that opens an `{#if}`
 * block, which wrote `pdf· 2017· 15 pages` (interface review item 9).
 */
export function metaLine(parts: (string | null | undefined | false)[]): string {
  return parts.filter((p): p is string => typeof p === 'string' && p.trim() !== '').join(' · ')
}
