// The top of the document page (docs/wireframes/document-page.md): which work is not done yet, how
// many keywords fit one line, and what to say when there is no abstract. Pure, so it is tested
// under node:test; the components in `screens/document-page/` only render what this returns.

import type { DocumentAbstract } from '../core/types/abstract.ts'
import type { TextCheckState } from '../core/types/textChecks.ts'
import type { ExtractionRecord } from '../core/types/extractionRecord.ts'
import type { RecordView } from './extractionRecord.ts'
import type { SourceMode } from './sourceviewer.ts'

/** The one line for work not done, and the *Re-run…* parts its button ticks. */
export interface NotDone {
  text: string
  parts: string[]
  tip: string
}

const CHECK = 'the check for text addressed to an AI'

/** One line for what was never done or is out of date; null when nothing waits. `null` arguments
 *  are answers that have not arrived, or failed: they say nothing. A finding is never here: it
 *  needs the reader, so it keeps its own box. */
export function notDone(check: TextCheckState | null, record: RecordView | null): NotDone | null {
  const never: string[] = []
  const old: string[] = []
  const parts: string[] = []
  if (check === 'not_checked') never.push(CHECK)
  if (check === 'stale') old.push(CHECK)
  if (check === 'not_checked' || check === 'stale') parts.push('checks')
  if (record?.kind === 'never') {
    never.push('figures, references and tables')
    parts.push('figures', 'references')
  }
  if (record?.kind === 'stale') {
    old.push(`what indexing found (${record.when})`)
    parts.push('text')
  }
  if (parts.length === 0) return null
  const lines: string[] = []
  if (never.length) lines.push(`Not done yet for this document: ${never.join('; ')}.`)
  if (old.length) lines.push(`Done before the text or the check changed: ${old.join('; ')}.`)
  return {
    text: lines.join(' '),
    parts,
    // Tables are read with the text, so the quick parts do not cover them. Said, not ticked:
    // re-reading the text takes minutes and replaces the indexed text.
    tip:
      record?.kind === 'never'
        ? 'Open Re-run… with these parts ticked. Tables are read with Text & chunks, which takes longer: tick it there'
        : 'Open Re-run… with these parts ticked',
  }
}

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

/** The author line is about two lines at most: a long list of authors, or a whole citation stored
 *  as the authors, would push the abstract off the first screen. Structural. */
const AUTHORS_CHARS = 160

/** "A. Author, B. Author · 2023", with whichever of the two is known. Long authors are cut at a
 *  word; `full` is then the whole text, for the hover, and null when nothing was cut. */
export function byline(authors: string | null, year: number | null): { text: string; full: string | null } {
  const all = authors?.trim() ?? ''
  const cut = all.length > AUTHORS_CHARS
  const shown = cut ? `${all.slice(0, AUTHORS_CHARS).replace(/[\s,;]+\S*$/, '')}…` : all
  return {
    text: [shown, year === null ? '' : String(year)].filter(Boolean).join(' · '),
    full: cut ? all : null,
  }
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

const FIELD_WORDS = { title: 'the title', authors: 'the authors', year: 'the year' }

/** "You wrote the title and the year. A re-run keeps them."; null when every value is the
 *  document's own. */
export function editedLine(fields: ('title' | 'authors' | 'year')[]): string | null {
  if (fields.length === 0) return null
  const words = fields.map((f) => FIELD_WORDS[f])
  const list = words.length === 1 ? words[0] : `${words.slice(0, -1).join(', ')} and ${words[words.length - 1]}`
  const them = fields.length === 1 && fields[0] !== 'authors' ? 'it' : 'them'
  return `You wrote ${list}. A re-run keeps ${them}.`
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

/** What indexing found, on the one line above the abstract: the check's word, then what was found,
 *  then how many things to look at. The details stay below, where the button goes. */
export function foundLine(
  health: string | null,
  record: RecordView | null,
): { text: string; flagged: boolean; look: string | null } {
  const flagged = health === 'marginal' || health === 'broken'
  const word = health === null ? 'Text not checked' : `${health[0].toUpperCase()}${health.slice(1)}`
  if (record === null || record.kind === 'loading') return { text: word, flagged, look: null }
  if (record.kind === 'never') return { text: `${word} · what it holds is not recorded yet`, flagged, look: null }
  if (record.kind === 'stale') return { text: `${word} · what was found is from before the text changed`, flagged, look: null }
  const warnings = record.record.warnings.length
  return {
    text: [word, ...passes(record.record)].join(' · '),
    flagged,
    look: warnings === 0 ? null : `${warnings} ${warnings === 1 ? 'thing' : 'things'} to look at`,
  }
}
