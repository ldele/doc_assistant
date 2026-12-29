// The top of the document page (docs/wireframes/document-page.md): how many keywords fit one line,
// what indexing found, and what to say when there is no abstract. Pure, so it is tested
// under node:test; the components in `screens/document-page/` only render what this returns.

import type { DocumentAbstract } from '../core/types/abstract.ts'
import type { ExtractionRecord } from '../core/types/extractionRecord.ts'
import type { LibraryDocument } from '../core/types/library.ts'
import type { FieldCheck } from '../core/types/needsALook.ts'
import type { RecordView } from './extractionRecord.ts'
import type { SourceMode } from './sourceviewer.ts'

/** The average width of a character of the keyword line (0.78rem), on the wide side, so the line
 *  comes out short rather than wrapped. Structural: it follows the type size. */
const KEYWORD_CHAR = 6.6
/** Room kept at the end of the line for the "12 more" button. */
const MORE_ROOM = 84

/** How many whole keywords fit one line `width` px wide; at least one, so the line is never only a
 *  button. All of them when they fit without it. */
export function keywordsThatFit(keywords: string[], width: number): number {
  const wide = (count: number) => keywords.slice(0, count).join(' · ').length * KEYWORD_CHAR
  if (wide(keywords.length) <= width) return keywords.length
  let count = keywords.length - 1
  while (count > 1 && wide(count) > width - MORE_ROOM) count--
  return Math.max(1, count)
}

/** The authors take about two lines at most: a long list of them, or a whole citation stored as the
 *  authors, would push the abstract off the first screen. Structural. */
const AUTHORS_CHARS = 160

/** Long text cut at a word; `full` is then the whole of it, for the hover, else null. */
function cutLong(text: string): { text: string; full: string | null } {
  if (text.length <= AUTHORS_CHARS) return { text, full: null }
  return { text: `${text.slice(0, AUTHORS_CHARS).replace(/[\s,;]+\S*$/, '')}…`, full: text }
}

/** What stands where the abstract would be. `beside`: the first page is shown next to it. */
export function noAbstractLine(state: DocumentAbstract['state'], beside: boolean, source: SourceMode): string {
  const why =
    state === 'no_text'
      ? 'This document’s extracted text is not on disk, so no abstract could be read.'
      : 'No abstract could be read from the text.'
  if (beside) return `${why} The first page is beside.`
  return source === 'pages' ? `${why} Source shows the first page.` : why
}

/** One pass of the record in a few words: "52 references", "no figures", "tables not looked for". */
function pass(state: string, count: number | null | undefined, one: string, many: string): string {
  if (state === 'found' || state === 'partial') {
    const n = count ?? 0
    return `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`
  }
  return state === 'none_found' ? `no ${many}` : `${many} not looked for`
}

function passes(r: ExtractionRecord): string[] {
  return [
    pass(r.states.references, r.references.entries, 'reference', 'references'),
    pass(r.states.figures, r.figures.found, 'figure', 'figures'),
    pass(r.states.tables, r.tables.extracted, 'table', 'tables'),
  ]
}

export interface MetadataRow {
  name: string
  value: string
  /** The whole value, when `value` cuts it. */
  full: string | null
  /** Nothing is known: `value` says so. */
  none: boolean
  yours: boolean
  check: FieldCheck | null
}

const FIELD_NAMES = { title: 'Title', authors: 'Authors', year: 'Year' } as const

/** The lines of a paper's *Metadata* block. The title is the page's heading, so it is a line only
 *  when it is to check. */
export function metadataRows(
  doc: Pick<LibraryDocument, 'title' | 'authors' | 'year' | 'doi' | 'edited_fields'>,
  checks: FieldCheck[],
): MetadataRow[] {
  const rows: MetadataRow[] = []
  for (const field of ['title', 'authors', 'year'] as const) {
    const check = checks.find((c) => c.field === field) ?? null
    if (field === 'title' && check === null) continue
    const value = doc[field]
    const none = value === null || value === ''
    const shown = cutLong(none ? 'Not known' : String(value).trim())
    rows.push({
      name: FIELD_NAMES[field],
      value: shown.text,
      full: shown.full,
      none,
      yours: doc.edited_fields.includes(field),
      check,
    })
  }
  const doi = doc.doi || 'None found in the document'
  rows.push({ name: 'DOI', value: doi, full: null, none: !doc.doi, yours: false, check: null })
  return rows
}

/** A field to check, on a list where its name is not beside it: "no authors", "year: older than…". */
export function checkText(f: FieldCheck): string {
  return f.missing ? `no ${f.field}` : `${f.field}: ${f.label}`
}

/** What indexing found, on the one line above the abstract: the check's word, what was found, and
 *  how many notes *What indexing found* has, at the foot of the page. Nothing here is a warning: what needs the reader has its own box
 *  (`LookHere`). */
export function foundLine(health: string | null, record: RecordView | null): string {
  const word = health === null ? 'Text not checked' : `${health[0].toUpperCase()}${health.slice(1)}`
  if (record === null || record.kind === 'loading') return word
  if (record.kind === 'never') return `${word} · what it holds is not recorded yet`
  if (record.kind === 'stale') return `${word} · what was found is from before the text changed`
  const notes = record.record.warnings.length
  const line = [word, ...passes(record.record)]
  if (notes > 0) line.push(`${notes} ${notes === 1 ? 'note' : 'notes'} at the foot of the page`)
  return line.join(' · ')
}
