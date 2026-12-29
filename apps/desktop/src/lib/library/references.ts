// One entry of a document's reference list, as the References block writes it (ROADMAP 122). Every
// entry has the same places: number, authors and year, title, where it was published, and a button
// that looks for the work on the web. A part the text did not show is left out. An entry that did
// not come apart at all (`split: false`) is shown by its own text, and says so.
import type { DocumentReference } from '../core/types'

/** A row's authors are about two lines at most: some papers have hundreds. Structural. */
const AUTHORS_CHARS = 160

/** What one row shows. `text` is set for an entry shown by its own words, and then `title`,
 *  `byline` and `venue` are null. */
export interface ReferenceRow {
  number: string | null
  byline: string | null
  /** All the authors, when `byline` cuts them. */
  allAuthors: string | null
  title: string | null
  venue: string | null
  text: string | null
}

function clean(s: string | null): string | null {
  const t = (s ?? '').replace(/\s+/g, ' ').trim()
  return t === '' ? null : t
}

/** The entry as the paper prints it: its text without the marks extraction leaves for italics,
 *  bold and code, and without the number, which has a place of its own. */
export function printedText(ref: Pick<DocumentReference, 'raw_text' | 'number'>): string | null {
  const text = clean(
    (ref.raw_text ?? '').replace(/(^|[^\w])[_*`]+/g, '$1').replace(/[_*`]+(?=[^\w]|$)/g, ''),
  )
  if (text === null || ref.number === null) return text
  const opening = /^\[([^[\]]*(?:\[[^\]]*\][^[\]]*)?)\]\s+/.exec(text)
  return opening && opening[1].replace(/[[\]\s]/g, '') === ref.number
    ? text.slice(opening[0].length)
    : text
}

/** Authors cut between two names, with an ellipsis; as they are when they fit. */
function shortAuthors(authors: string): string {
  if (authors.length <= AUTHORS_CHARS) return authors
  const cut = authors.slice(0, AUTHORS_CHARS)
  const at = cut.lastIndexOf(', ')
  return `${at > 0 ? cut.slice(0, at) : cut}…`
}

/** What a reference's row shows. `asPrinted`: the reader asked for the paper's own words. */
export function referenceRow(ref: DocumentReference, asPrinted: boolean): ReferenceRow {
  const number = clean(ref.number)
  const printed = printedText(ref)
  const title = clean(ref.library_title) ?? clean(ref.title)
  if (printed !== null && (asPrinted || (!ref.split && ref.document_id === null)))
    return { number, byline: null, allAuthors: null, title: null, venue: null, text: printed }
  const authors = clean(ref.authors)
  const short = authors === null ? null : shortAuthors(authors)
  return {
    number,
    byline: [short, ref.year].filter((p) => p !== null).join(' · ') || null,
    allAuthors: short === authors ? null : authors,
    title: title ?? clean(ref.filename),
    venue: clean(ref.venue),
    text: null,
  }
}

/** The *Find on the web* button of one reference: the word on it, its name for a screen reader,
 *  and the hover text, which says where it goes. Null when there is nothing to look for. */
export interface WebButton {
  label: string
  name: string
  hover: string
  url: string
}

export function webButton(ref: DocumentReference): WebButton | null {
  if (ref.web_url === null || ref.web_kind === null) return null
  const what = clean(ref.library_title) ?? clean(ref.title) ?? `reference ${ref.number ?? ''}`.trim()
  const url = ref.web_url
  const label = { doi: 'DOI', arxiv: 'arXiv', search: 'Search' }[ref.web_kind]
  const hover =
    ref.web_kind === 'search'
      ? 'Search for this title on scholar.google.com, in your browser'
      : `Open ${url.replace('https://', '')} in your browser`
  return { label, name: `${label}: find on the web, ${what}`, hover, url }
}

/** The line under the list: how much of it is shown, and how many entries kept their own text. */
export function listNote(total: number, shown: number, unsplit: number): string {
  const n = (v: number): string => v.toLocaleString('en-US')
  const parts: string[] = []
  if (shown < total)
    parts.push(`Showing ${n(shown)} of ${n(total)}, every one in your library included.`)
  parts.push("Read from the document's own list, in its order.")
  if (unsplit > 0)
    parts.push(
      unsplit === 1
        ? '1 entry could not be split into its parts and is shown as printed.'
        : `${n(unsplit)} entries could not be split into their parts and are shown as printed.`,
    )
  return parts.join(' ')
}

/** What to say between two entries whose numbers skip, keyed by the row the line stands above. It
 *  says *may*: the app cannot know whether the paper itself skips. A number the next one falls back
 *  below is taken for a misread one or for a new list, and says nothing. */
export function numberGaps(numbers: (string | null)[]): Map<number, string> {
  const out = new Map<number, string>()
  const read = numbers.flatMap((v, i) => (v !== null && /^\d{1,5}$/.test(v) ? [{ i, v: Number(v) }] : []))
  read.forEach(({ i, v }, k) => {
    const before = read[k - 1]
    const after = read[k + 1]
    if (!before || v <= before.v + 1 || (after && after.v <= v)) return
    const missing = v - before.v === 2 ? 'An entry' : 'Entries'
    out.set(i, `The numbers go from ${before.v} to ${v}. ${missing} may be missing here.`)
  })
  return out
}
