// What the *Mentions* view says of each place (ADR-059): pure, one sentence per reason the finder
// gives. The reasons are `knowledge/mentions.py`'s constants.

import type { ConceptMentions, DocumentMentions, MentionPlace, MentionRole } from '../core/types'

const HOW: Record<string, string> = {
  form: 'as written',
  inflected: 'plural or possessive',
  repaired: 'broken by the text extraction',
  short_form: 'short form',
  meaning: 'means this here',
  definition: 'short form, where it is defined',
  derived: 'related word',
  words_apart: 'its words, apart',
  refers_back: 'refers back to it',
  part_word: 'another word for it',
  in_longer: 'part of a longer concept',
  in_references: 'in the reference list',
  other_meaning: 'means something else here',
  other_short: 'short for something else here',
  cited_author: 'a cited author',
  too_general: 'too general a word to tell',
}

/** How one place was found, or why it was set apart, with the word it rests on. */
export function mentionReason(p: MentionPlace): string {
  const reason = HOW[p.how] ?? p.how
  if (p.other_label) return `${reason}: ${p.other_label}`
  if (p.how === 'short_form' && p.detail) return `${reason} of ${p.detail}`
  return reason
}

const ROLE: Record<MentionRole, string> = {
  counts: 'mentions',
  proposes: 'not counted: possible mentions, and its reference list',
  apart: 'set apart',
}
export const roleTitle = (role: MentionRole): string => ROLE[role]

/** The places of one document under the role they have, empty roles left out. */
export function placesByRole(d: DocumentMentions): { role: MentionRole; total: number; places: MentionPlace[] }[] {
  const totals: Record<MentionRole, number> = { counts: d.counted, proposes: d.proposed, apart: d.apart }
  return (['counts', 'proposes', 'apart'] as const)
    .map((role) => ({ role, total: totals[role], places: d.places.filter((p) => p.role === role) }))
    .filter((g) => g.total > 0)
}

/** One line over the list: what was found, and in how many of the documents that use the word. */
export function mentionSummary(m: ConceptMentions): string {
  const n = (role: MentionRole): number =>
    m.found.filter((f) => f.role === role).reduce((sum, f) => sum + f.places, 0)
  const read = Math.min(m.page_size, Math.max(0, m.documents_using - m.offset))
  const many = (x: number, one: string, more: string): string =>
    `${x.toLocaleString('en-US')} ${x === 1 ? one : more}`
  const parts = [
    `${many(n('counts'), 'mention', 'mentions')} in ${many(m.documents.filter((d) => d.counted > 0).length, 'document', 'documents')}`,
  ]
  // A title in a reference list names the concept; it is not the document saying it (ROADMAP 95).
  const listed = m.found.find((f) => f.how === 'in_references')?.places ?? 0
  const possible = n('proposes') - listed
  if (possible > 0) parts.push(`${possible.toLocaleString('en-US')} possible`)
  if (listed > 0) parts.push(`${listed.toLocaleString('en-US')} in reference lists`)
  if (n('apart') > 0) parts.push(`${n('apart').toLocaleString('en-US')} set apart`)
  const whole = read >= m.documents_using
  return parts.join(' · ') + (whole ? '' : `, in ${read} of the ${m.documents_using.toLocaleString('en-US')} documents that use it`)
}

/** Said when the graph's count is another one than this list's: the graph counted when it was last
 *  built, and by the name and forms it was given. `''` when they agree, or when this is one page of
 *  several and there is no whole count to compare. */
export function graphCountNote(m: ConceptMentions, graphDocs: number): string {
  if (m.index_missing || m.documents_using > m.page_size) return ''
  const here = m.documents.filter((d) => d.counted > 0).length
  if (here === graphDocs) return ''
  return `The graph counted ${graphDocs.toLocaleString('en-US')} ${graphDocs === 1 ? 'document' : 'documents'} when it was last built.`
}

/** Text around a mention on one line: the document's line breaks and markdown marks left out. */
export function plain(text: string): string {
  return text
    .replace(/<!--[\s\S]*?(-->|$)/g, ' ')
    .replace(/<\/?[a-z]+\s*\/?>/gi, ' ')
    .replace(/\*+|`+|(?<!\w)_+|_+(?!\w)|^#+\s/gm, '')
    .replace(/[\s|]+/g, ' ')
}
